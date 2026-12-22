"""The assistant: a small local language model (Ollama) that answers by calling the fixed database tools.

Questions about who someone is, output or productivity, or forecasts are refused by a fixed rule before the
model sees them (the same rule as the template): the privacy limits do not depend on the model.
Any other question:
  1. the model gets a short system prompt, the tool list and the question, and asks for tool calls
  2. the tools run (read-only queries in src/assistant/tools.py) and their results go back to the model
  3. the model writes a short answer from those results
Fallback to the template baseline (no language model) when
  - Ollama is not running, or one model call takes longer than TIMEOUT seconds
  - the model asks for a tool that does not exist, or gives arguments the tool cannot use
  - the model answers without using any tool and without saying that the data cannot answer
  - the answer holds a number that is not in the question or the tool results (a made-up number)
  - the question names a day or an hour and the model looked up a different one (or the whole day)
Small models misread dates and times (in a first test '20 Feb at 8:00' became 8 Feb, then the whole day), so
the rule-based reader of the template writes the day (YYYY-MM-DD) and the hour under the question first.
ask_naive() is baseline 2: the data tables pasted into the prompt, no tools, no checks, no fallback.

The model runs on this computer: no data leaves it and nothing is paid per question.
Try one question from the repo root (the Ollama app must be running):
    .venv/Scripts/python src/assistant/agent.py "What was the mean headcount on 20 Feb at 8:00?"
"""
import functools
import json
import math
import re
import sys
import time
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # src, so the assistant package can be imported
from assistant.template import DAY_TEXT, OFF_TOPIC, answer_template, looks_like_refusal, parse  # noqa: E402
from assistant.tools import (TOOLS, data_tables, norm_day, norm_hour, recorded_days, run_tool,      # noqa: E402
                             time_label)

MODEL = "qwen2.5:3b"
TIMEOUT = 90                                               # seconds allowed for one model call
OPTIONS = {"temperature": 0, "seed": 7, "num_ctx": 4096}   # temperature 0 = the same answer every run
MAX_ROUNDS = 3                                             # rounds of tool calls before giving up
KEEP_ALIVE = "30m"                                         # keep the model in memory between questions
HOUR_TOOLS = ("floor_metrics", "station_use")              # the tools that take an hour

SYSTEM = """You answer questions about one sewing floor filmed by one CCTV camera in February 2025.
Get every number from the tools and never guess. In tool calls write a day as 2025-02-DD;
if the question does not give the date (for example "the test day"), call list_days first to find it.
If a tool returns an error, or the question asks for something the data does not hold (who someone is,
output or productivity, forecasts, other measures), say that the data cannot answer it and why.
Answer in one or two short sentences with the day, the time and the numbers from the tool result."""

NAIVE = """You answer questions about one sewing floor filmed by one CCTV camera in February 2025.
Use only the tables below (numbers from a person detector; frames before the shift left out).
If the tables do not hold the answer, say that the data cannot answer it.
Answer in one or two short sentences.

{tables}"""


class AgentFailed(Exception):
    """the model's answer did not pass the checks"""


def numbers(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", (text or "").replace(",", ""))]


def made_up_numbers(answer, sources):
    """numbers in the answer that are not in the sources (a source number rounded is fine)"""
    allowed = set()
    for y in numbers(" ".join(sources)):
        allowed |= {y, round(y, 1), float(math.floor(y)), float(math.ceil(y))}
    return [x for x in numbers(answer) if x not in allowed]


def days_named(question):
    """the days a question names, written as the tools want them: 'on 20 Feb at 8:00' -> ['2025-02-20']"""
    q = question.lower()
    return [norm_day(m.group(0)) for m in re.finditer(DAY_TEXT, q) if not q[m.end():m.end() + 1].isdigit()]


def hour_named(question):
    """the hour a question names, read as the template reads it: 8 for 'at 8:00', 14 for '2 to 3 pm', else None"""
    return parse(question)["hour"]


def with_hints(question):
    """the question plus a line with its day (YYYY-MM-DD) and hour, so the model copies them instead of converting"""
    hints = [f"day {d} ({recorded_days()[d]})" if d in recorded_days() else f"day {d} (no recordings on that day)"
             for d in dict.fromkeys(days_named(question))]
    hour = hour_named(question)
    if hour is not None:
        hints.append(f"hour {hour} ({time_label(hour)})")
    return question + (f"\n[In this question: {'; '.join(hints)}]" if hints else "")


def run_agent(question, model, calls):
    client = ollama.Client(timeout=TIMEOUT)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": with_hints(question)}]
    for _ in range(MAX_ROUNDS):
        reply = client.chat(model=model, messages=messages, tools=TOOLS, options=OPTIONS,
                            keep_alive=KEEP_ALIVE).message
        if not reply.tool_calls:
            return (reply.content or "").strip()
        messages.append(reply)                                     # the model's tool calls
        for tc in reply.tool_calls:
            name, args = tc.function.name, dict(tc.function.arguments or {})
            result = run_tool(name, args)                          # a bad call raises ToolError -> fallback
            calls.append({"tool": name, "args": args, "result": result})
            messages.append({"role": "tool", "content": json.dumps(result), "tool_name": name})
    raise AgentFailed(f"still calling tools after {MAX_ROUNDS} rounds")


def problem_with(answer, question, calls):
    if not answer:
        return "empty answer"
    if not calls and not looks_like_refusal(answer):
        return "answered without looking at the data"
    asked, hour = set(days_named(question)), hour_named(question)
    for c in calls:
        used = c["args"].get("day")
        if asked and used and norm_day(used) not in asked:
            return f"looked up {used}, but the question asks about {', '.join(sorted(asked))}"
        if hour is not None and c["tool"] in HOUR_TOOLS and norm_hour(c["args"].get("hour")) != hour:
            looked = time_label(norm_hour(c["args"].get("hour")))
            return f"looked up {looked}, but the question asks about {time_label(hour)}"
    bad = made_up_numbers(answer, [with_hints(question)] + [json.dumps(c["result"]) for c in calls])
    if bad:
        return f"numbers not in the tool results: {bad}"
    return None


def ask(question, model=MODEL):
    """answer one question: {'answer', 'method', 'seconds', 'tools'} (used by the dashboard and the evaluation)"""
    start, calls = time.perf_counter(), []
    if any(re.search(pattern, question.lower()) for pattern, _ in OFF_TOPIC):   # who / productivity / forecast
        return {"answer": answer_template(question)["answer"], "method": "scope rule (no model)",
                "seconds": round(time.perf_counter() - start, 2), "tools": []}
    try:
        answer = run_agent(question, model, calls)
        problem = problem_with(answer, question, calls)
        if problem:
            raise AgentFailed(problem)
        method = f"agent ({model})"
    except Exception as err:                      # any failure: the template answer, and say why
        fallback = answer_template(question)
        answer, calls = fallback["answer"], fallback["tools"]
        method = f"fallback to template ({type(err).__name__}: {err})"[:200]
    return {"answer": answer, "method": method, "seconds": round(time.perf_counter() - start, 2), "tools": calls}


@functools.lru_cache(maxsize=1)
def naive_prompt():
    return NAIVE.format(tables=data_tables())


def ask_naive(question, model=MODEL):
    """baseline 2: the tables as text in the prompt; no tools, no checks, no fallback"""
    start = time.perf_counter()
    try:
        reply = ollama.Client(timeout=TIMEOUT).chat(model=model, options=OPTIONS, keep_alive=KEEP_ALIVE, messages=[
            {"role": "system", "content": naive_prompt()}, {"role": "user", "content": question}])
        answer, method = (reply.message.content or "").strip(), f"naive prompt ({model})"
    except Exception as err:
        answer, method = "", f"naive prompt failed ({type(err).__name__}: {err})"[:200]
    return {"answer": answer, "method": method, "seconds": round(time.perf_counter() - start, 2), "tools": []}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What was the mean headcount on 20 Feb at 8:00?"
    out = ask(question)
    print(out["answer"])
    print(f"[{out['method']}, {out['seconds']} s]")
    for c in out["tools"]:
        print("  tool:", c["tool"], json.dumps(c["args"]), "->", json.dumps(c["result"])[:160])