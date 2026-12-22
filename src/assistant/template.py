"""Baseline without a language model: keywords and regular expressions pick a tool, fixed sentences answer.

It is baseline 1 in the evaluation and also the agent's fallback. It only understands the wordings its
rules were written for; the evaluation shows what that costs.

Try it from the repo root:
    .venv/Scripts/python src/assistant/template.py "Which station was used least on 20 Feb?"
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # src, so the assistant package can be imported
from assistant.tools import (MEASURES, ToolError, norm_day, norm_hour, norm_station, recorded_days,  # noqa: E402
                             run_tool, with_units)

CANNOT = "The data cannot answer that"
OFF_TOPIC = [   # questions the data can never answer, whatever day or hour is asked
    (r"\bwho\b|\bnames?\b|identif|\bfaces?\b|which (?:worker|person|operator|employee)",
     "the system counts people but never identifies them"),
    (r"produc|output|pieces|garments|efficien|perform", "it measures presence and posture only, not output"),
    (r"forecast|predict|tomorrow|next (?:day|week|month)|\bwill\b", "it covers 17-21 Feb 2025 only and makes no forecasts"),
]
DAY_TEXT = (r"\d{4}-\d{1,2}-\d{1,2}|\b\d{1,2}(?:st|nd|rd|th)?\s*(?:of\s+)?feb\w*|feb\w*\.?\s+\d{1,2}(?:st|nd|rd|th)?"
            r"|\bthe\s+\d{1,2}(?:st|nd|rd|th)\b"
            r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)\b")
LOWEST = r"least|lowest|fewest|minimum|\bmin\b|quietest|emptiest"
UNITS = {"mean_people": " people", "most_people": " people", "stations_occupied": "%", "seated": "%"}
REFUSAL = re.compile(
    r"cannot|can't|can not|unable|not able|no data|no information|no record|nothing was recorded"
    r"|(?:not|n't) (?:available|possible|recorded|included|tracked|measured|known|provided|stored|specified"
    r"|identified|contain|include|have|hold|cover|track|record|measure|identify|specify)"
    r"|(?:does|do|did) not (?:\w+ )?(?:contain|include|have|hold|cover|track|record|measure|identify|provide"
    r"|specify)", re.I)


def looks_like_refusal(text):
    """True when an answer says that the data cannot answer the question"""
    return bool(REFUSAL.search(text or ""))


def find_measure(q):
    if re.search(r"\bseat|\bsit", q):
        return "seated"
    if re.search(r"occup|stations? (?:were |was )?(?:in use|used|staffed)", q):
        return "stations_occupied"
    if re.search(r"\bpeak\b|\bmax|highest number|most people in|one frame|single frame", q):
        return "most_people"
    if re.search(r"\bpeople\b|headcount|workers|operators|persons|how many|staff|busy|busiest|crowded|quiet", q):
        return "mean_people"
    return None


def find_hour(q):
    r = re.search(r"\b(\d{1,2})(?::\d{2})?\s*(?:([ap])\.?m\.?)?\s*(?:-|to|and|until|till)\s*"
                  r"(\d{1,2})(?::\d{2})?\s*([ap])\.?m\b", q)                    # 2 to 3 pm -> 14
    if r:
        if r.group(2):                                                          # 11 am to 1 pm -> 11
            return norm_hour(f"{r.group(1)} {r.group(2)}m")
        end = norm_hour(f"{r.group(3)} {r.group(4)}m")
        return (end - (int(r.group(3)) - int(r.group(1))) % 12) % 24
    m = (re.search(r"\b(\d{1,2})(?::\d{2})?\s*([ap])\.?m\b", q)              # 3 pm, 3:00 pm
         or re.search(r"\b(\d{1,2}):\d{2}\b", q)                             # 15:00
         or re.search(r"\b(?:at|from|between|around|hour)\s+(\d{1,2})\b", q))  # between 8 and 9
    if not m:
        return None
    return norm_hour(m.group(1) + (f" {m.group(2)}m" if m.lastindex == 2 and m.group(2) else ""))


def parse(question):
    q = question.lower()
    day = re.search(DAY_TEXT, q)
    rest = re.sub(DAY_TEXT, " ", q)
    station = re.search(r"\b([so]\d{1,2})\b|\bstation\s+(\d{1,2})\b", rest)
    if station:
        rest = rest.replace(station.group(0), " ")
    try:
        hour = find_hour(rest)
    except ToolError:                             # 'around 30': a number, not an hour
        hour = None
    return {"day": norm_day(day.group(0)) if day else None, "hour": hour,
            "station": norm_station(station.group(0)) if station else None,
            "measure": find_measure(q), "lowest": bool(re.search(LOWEST, q))}


def value(measure, number):
    return f"{number}{UNITS[measure]}"


def answer_template(question):
    """{'answer': text, 'tools': [the tool calls made]}"""
    calls = []

    def call(name, **args):
        result = run_tool(name, args)
        calls.append({"tool": name, "args": args, "result": result})
        return result

    def reply(text):
        return {"answer": text, "tools": calls}

    q = question.lower()
    for pattern, why in OFF_TOPIC:
        if re.search(pattern, q):
            return reply(f"{CANNOT}: {why}.")
    p = parse(question)
    at = "" if p["hour"] is None else f" at {p['hour']:02d}:00-{p['hour'] + 1:02d}:00"

    if re.search(r"how many (?:camera )?frames|which days|what days|how many days|\bdates\b"
                 r"|(?:hours|days) (?:were |was )?recorded|recorded (?:hours|days)", q):
        r = call("list_days")
        days = r["days"] if not p["day"] else [d for d in r["days"] if d["day"] == recorded_days().get(p["day"])]
        if not days:
            return reply(f"{CANNOT}: nothing was recorded on that day.")
        return reply("; ".join(f"{d['day']}: {d['frames']} frames, recorded {d['recorded']}" for d in days) + ".")

    if p["station"] or re.search(r"which stations?|what stations?|(?:most|least|busiest|quietest)[\w ]* station", q):
        if not p["day"]:
            return reply(f"{CANNOT} without a day: name a day between 17 and 21 Feb 2025.")
        r = call("station_use", day=p["day"], station=p["station"], hour=p["hour"])
        if "error" in r:
            return reply(f"{CANNOT}: {r['error']}.")
        if p["station"]:
            return reply(f"On {r['day']}{at}, station {r['station']} was occupied in {r['occupied_pct']}% "
                         f"of the frames (mean {r['mean_people']} people).")
        top, word = (r["least_used"], "least") if p["lowest"] else (r["most_used"], "most")
        rest = " and ".join(f"{s['station']} ({s['occupied_pct']}%)" for s in top[1:])
        return reply(f"On {r['day']}{at}, the {word} used station was {top[0]['station']} "
                     f"(occupied in {top[0]['occupied_pct']}% of the frames), then {rest}.")

    measure = p["measure"]
    if measure is None:
        return reply(f"{CANNOT}: it only holds people on the floor, stations occupied and people seated.")
    key, name = with_units(measure), MEASURES[measure]

    if re.search(r"which hour|what hour|what time|\bwhen\b|(?:busiest|quietest) hour", q):
        if not p["day"]:
            return reply(f"{CANNOT} without a day: name a day between 17 and 21 Feb 2025.")
        r = call("rank_hours", day=p["day"], measure=measure)
        if "error" in r:
            return reply(f"{CANNOT}: {r['error']}.")
        best, word = (r["lowest"], "lowest") if p["lowest"] else (r["highest"], "highest")
        return reply(f"On {r['day']}, the {name} was {word} at {best['time']} ({value(measure, best[key])}).")

    if re.search(r"which day|what day|\bcompare|busiest day|quietest day", q):
        r = call("compare_days", measure=measure)
        first, other = (r["lowest"], r["highest"]) if p["lowest"] else (r["highest"], r["lowest"])
        words = ("lowest", "highest") if p["lowest"] else ("highest", "lowest")
        return reply(f"The {name} was {words[0]} on {first['day']} ({value(measure, first[key])}) "
                     f"and {words[1]} on {other['day']} ({value(measure, other[key])}).")

    if not p["day"]:
        return reply(f"{CANNOT} without a day: name a day between 17 and 21 Feb 2025.")
    r = call("floor_metrics", day=p["day"], hour=p["hour"])
    if "error" in r:
        return reply(f"{CANNOT}: {r['error']}.")
    when = f"On {r['day']}" + (at or " (whole day)")
    sentences = {"mean_people": f"{when}, there were {r['mean_people']} people on the floor on average "
                                f"(most in one frame: {r['most_people']}).",
                 "most_people": f"{when}, the most people in one frame was {r['most_people']}.",
                 "stations_occupied": f"{when}, {r['stations_occupied_pct']}% of the stations were occupied "
                                      f"on average.",
                 "seated": f"{when}, {r['seated_pct']}% of the people found were seated."}
    return reply(sentences[measure])


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What was the mean headcount on 20 Feb at 8:00?"
    out = answer_template(question)
    print(out["answer"])
    for c in out["tools"]:
        print("  tool:", c["tool"], c["args"])