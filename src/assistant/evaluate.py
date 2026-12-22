"""Evaluate the assistant on eval/questions.csv: the agent against the two baselines.

  template  keywords + regular expressions + fixed sentences, no language model          (baseline 1)
  naive     the language model with the data tables pasted into its prompt, no tools        (baseline 2)
  agent     the language model calling the fixed database tools, with checks and fallback   (improved)

Each question has its own SQL (gold_sql) that gives the right answer: {F} stands for the model's frames
with their station occupancy (before the shift left out), {S} for the station rows with day and hour.
An answer is
  correct       answerable question: the gold value is in the answer (for a station, hour or day: the
                first one named); unanswerable question: the answer says the data cannot answer
  refused       says the data cannot answer although the question was answerable
  hallucinated  states a wrong value, or answers an unanswerable question
Before the first timed question of naive and of agent, one untimed call reads that method's long fixed prompt
(the tables, or the tool list): Ollama keeps it cached, so the times are those of a running assistant.
Results: eval/results.csv (one row per question and method, saved after every answer, so a stopped run
goes on where it stopped) and the summaries in docs/results/: assistant_eval.csv (per method),
assistant_by_kind.csv and assistant_by_wording.csv (standard wording vs everyday wording).

Run from the repo root (the Ollama app must be running for naive and agent):
    .venv/Scripts/python src/assistant/evaluate.py --gold                     (the gold answers only)
    .venv/Scripts/python src/assistant/evaluate.py --methods template         (seconds, no model)
    .venv/Scripts/python src/assistant/evaluate.py --ids q01,q21,q24,q34      (quick test, all methods)
    .venv/Scripts/python src/assistant/evaluate.py                            (all 40 questions)
"""
import argparse
import re
import sys
import time
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # src
from assistant.agent import (KEEP_ALIVE, MODEL, OPTIONS, SYSTEM, ask, ask_naive, naive_prompt,  # noqa: E402
                             numbers)
from assistant.template import DAY_TEXT, answer_template, looks_like_refusal   # noqa: E402
from assistant.tools import TOOLS, norm_day, norm_station                  # noqa: E402
from db import query                                                       # noqa: E402

QUESTIONS, RESULTS, SUMMARY = Path("eval/questions.csv"), Path("eval/results.csv"), Path("docs/results")
F = """(SELECT f.day, f.hour, f.headcount, f.seated, f.standing, 1.0 * o.occupied / o.stations AS occupancy
        FROM frames f
        LEFT JOIN (SELECT frame, COUNT(*) AS stations, SUM(people > 0) AS occupied
                   FROM station_occupancy WHERE source = 'model' GROUP BY frame) o ON o.frame = f.frame
        WHERE f.source = 'model' AND f.period != 'pre_shift')"""
S = """(SELECT o.station, o.people, f.day, f.hour
        FROM station_occupancy o JOIN frames f ON f.source = o.source AND f.frame = o.frame
        WHERE o.source = 'model')"""
DATES_TIMES = (r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?feb\w*(?:,?\s+\d{4})?"
               r"|feb\w*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*[ap]\.?m\b"
               r"|\b20\d\d\b|\b[so]\d{1,2}\b")
METHODS = {"template": lambda q, model: {**answer_template(q), "method": "template"},
           "naive": ask_naive,
           "agent": ask}


def gold_answer(row):
    if row.answer_type == "none":
        return None
    return query(row.gold_sql.replace("{F}", F).replace("{S}", S)).iat[0, 0]


def first_hour(text):
    m = re.search(r"\b(\d{1,2}):\d{2}\b|\b(\d{1,2})\s*([ap])\.?m\b|\b(?:at|from|between|around)\s+(\d{1,2})\b",
                  text, re.I)
    if not m:
        return None
    if m.group(1):
        return int(m.group(1))
    if m.group(2):
        hour = int(m.group(2))
        return hour + 12 if m.group(3).lower() == "p" and hour < 12 else hour
    return int(m.group(4))


def is_correct(answer, answer_type, gold):
    """is the gold value in the answer? (dates, times and station ids are taken out before reading numbers)"""
    text = answer or ""
    if answer_type == "station":
        m = re.search(r"\b[SO]\s?\d{1,2}\b", text, re.I)
        return bool(m) and norm_station(m.group(0)) == gold
    if answer_type == "hour":
        return first_hour(text) == int(gold)
    if answer_type == "day":
        m = re.search(DAY_TEXT, text.lower())
        return bool(m) and norm_day(m.group(0)) == gold
    found = numbers(re.sub(DATES_TIMES, " ", text, flags=re.I))
    g = float(gold)
    if answer_type == "count":
        return g in found
    if answer_type == "percent":                    # 47% or 0.47
        return any(abs(x - g) <= 1 or (x <= 1 and abs(100 * x - g) <= 1) for x in found)
    return any(abs(x - g) <= 0.05 or (x.is_integer() and abs(x - g) <= 0.5) for x in found)   # 16.9 or 17


def score(row, gold, answer):
    if row.answer_type == "none":
        correct = refused = looks_like_refusal(answer)
    else:                                           # a refusal is never correct, even if it holds a number
        refused = looks_like_refusal(answer)
        correct = not refused and is_correct(answer, row.answer_type, gold)
    return {"correct": correct, "refused": refused, "hallucinated": bool(answer) and not correct and not refused}


def ollama_ready(model):
    """load the model once (not timed); False when Ollama is not running or the model is missing"""
    try:
        ollama.Client(timeout=600).chat(model=model, messages=[{"role": "user", "content": "Reply with OK."}],
                                        options=OPTIONS)
        return True
    except Exception as err:
        print(f"Ollama is not ready ({type(err).__name__}: {err}).\n"
              "Open the Ollama app (and run: ollama pull qwen2.5:3b), then run this again. Skipping naive and agent.")
        return False


def warm_up(method, model):
    """one untimed call with the method's fixed prompt, so the first timed question does not pay for reading it"""
    system, tools = (naive_prompt(), None) if method == "naive" else (SYSTEM, TOOLS)
    ollama.Client(timeout=600).chat(model=model, options=OPTIONS, keep_alive=KEEP_ALIVE, tools=tools, messages=[
        {"role": "system", "content": system}, {"role": "user", "content": "Reply with OK."}])


def summarise(res):
    def one(g):
        ans, una = g[g["answer_type"] != "none"], g[g["answer_type"] == "none"]
        return pd.Series({"questions": len(g), "accuracy": g["correct"].mean(),
                          "answerable correct": ans["correct"].mean(), "unanswerable refused": una["correct"].mean(),
                          "hallucination rate": g["hallucinated"].mean(), "refused answerable": ans["refused"].mean(),
                          "median s": g["seconds"].median(), "p90 s": g["seconds"].quantile(0.9),
                          "fallbacks": int(g["fallback"].sum()),
                          "scope rule": int(g["used"].astype(str).str.startswith("scope rule").sum())})
    order = [m for m in METHODS if m in set(res["method"])]
    table = res.groupby("method").apply(one, include_groups=False).reindex(order).round(3)
    by_kind = res.pivot_table(index="kind", columns="method", values="correct", aggfunc="mean")[order].round(2)
    by_wording = res.pivot_table(index="wording", columns="method", values="correct", aggfunc="mean")[order].round(2)
    return table, by_kind, by_wording


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="template,naive,agent")
    ap.add_argument("--ids", default="", help="only these questions, e.g. q01,q21")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--gold", action="store_true", help="print the gold answers and stop")
    ap.add_argument("--fresh", action="store_true", help="delete eval/results.csv and start again")
    args = ap.parse_args()

    qs = pd.read_csv(QUESTIONS, dtype=str, keep_default_na=False)
    if args.ids:
        qs = qs[qs["id"].isin(args.ids.split(","))]
    gold = {row.id: gold_answer(row) for row in qs.itertuples()}
    if args.gold:
        print(qs.assign(gold=qs["id"].map(gold))[["id", "answer_type", "gold", "question"]].to_string(index=False))
        return
    if args.fresh and RESULTS.exists():
        RESULTS.unlink()
    done = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=["method", "id"])
    finished = set(zip(done["method"], done["id"]))

    methods = args.methods.split(",")
    llm_ok = any(m != "template" for m in methods) and ollama_ready(args.model)
    for method in methods:
        if method != "template" and not llm_ok:
            continue
        todo = [row for row in qs.itertuples() if (method, row.id) not in finished]
        if todo and method != "template":
            warm_up(method, args.model)
        for row in todo:
            start = time.perf_counter()
            out = METHODS[method](row.question, args.model)
            seconds = time.perf_counter() - start
            s = score(row, gold[row.id], out["answer"])
            record = {"method": method, "id": row.id, "kind": row.kind, "wording": row.wording,
                      "answer_type": row.answer_type,
                      "question": row.question, "gold": gold[row.id], "answer": out["answer"], "used": out["method"],
                      "fallback": out["method"].startswith("fallback"), "seconds": round(seconds, 2), **s}
            pd.DataFrame([record]).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
            verdict = "correct" if s["correct"] else "refused" if s["refused"] else "WRONG"
            print(f"{method:8} {row.id} {seconds:6.1f} s  {verdict:7}  {out['answer'][:100]}")

    res = pd.read_csv(RESULTS)
    res = res[res["id"].isin(qs["id"])]
    table, by_kind, by_wording = summarise(res)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    table.to_csv(SUMMARY / "assistant_eval.csv")
    by_kind.to_csv(SUMMARY / "assistant_by_kind.csv")
    by_wording.to_csv(SUMMARY / "assistant_by_wording.csv")
    print("\nSummary (saved to docs/results/assistant_eval.csv):")
    print(table.to_string())
    print("\nShare correct by kind of question (docs/results/assistant_by_kind.csv):")
    print(by_kind.to_string())
    print("\nShare correct by wording of the question (docs/results/assistant_by_wording.csv):")
    print(by_wording.to_string())


if __name__ == "__main__":
    main()