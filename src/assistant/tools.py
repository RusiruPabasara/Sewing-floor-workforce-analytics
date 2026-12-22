"""Fixed database queries ("tools") that the assistant may call.

The language model never writes SQL and never sees a camera frame. It can only pick one of these
functions and fill in its arguments (a day, an hour, a station, a measure). Each function checks its
arguments, runs a read-only query on data/processed/floor.db and returns a small dict of numbers, or
{"error": "..."} when the data cannot answer (a day, hour or station that was not recorded).

Measures (same definitions as src/metrics.py and the dashboard; numbers from the detector + posture model):
  mean_people        mean number of people found per frame
  most_people        highest number of people in one frame
  stations_occupied  % of the stations of that layout with at least one person, mean over the frames
  seated             % of the people found who were seated
Frames before the shift (18 Feb 06:00-07:17, empty floor) are left out, as in the dashboard.

Try the tools without any language model, from the repo root:
    .venv/Scripts/python src/assistant/tools.py
"""
import functools
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # src, so db.py can be imported
from db import query                                              # noqa: E402

MEASURES = {"mean_people": "mean number of people on the floor", "most_people": "most people in one frame",
            "stations_occupied": "% of stations occupied", "seated": "% of people seated"}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SPLITS = {"train": "training day", "val": "validation day", "test": "test day"}
MIN_FRAMES = 10            # rank_hours leaves out an hour with fewer frames (17 Feb 13:59 is one frame)

# every kept frame of the model, with its station occupancy; before-the-shift frames left out
FRAMES = """
    SELECT f.day, f.hour, f.ts, f.split, f.headcount, f.seated, f.standing,
           1.0 * o.occupied / o.stations AS occupancy
    FROM frames f
    LEFT JOIN (SELECT frame, COUNT(*) AS stations, SUM(people > 0) AS occupied
               FROM station_occupancy WHERE source = 'model' GROUP BY frame) o ON o.frame = f.frame
    WHERE f.source = 'model' AND f.period != 'pre_shift'"""

STATIONS = """
    SELECT o.station, COUNT(*) AS frames, 100.0 * AVG(o.people > 0) AS occupied, AVG(o.people) AS people
    FROM station_occupancy o JOIN frames f ON f.source = o.source AND f.frame = o.frame
    WHERE o.source = 'model' AND f.day = :day AND (:hour IS NULL OR f.hour = :hour)
    GROUP BY o.station"""


class ToolError(Exception):
    """the model asked for a tool that does not exist, or gave arguments the tool cannot use"""


class NoData(Exception):
    """the arguments are fine but the data does not hold the answer (the tool returns {'error': ...})"""


# ---------- reading the arguments ----------

@functools.lru_cache(maxsize=1)
def recorded_days():
    """{'2025-02-17': 'Mon 17 Feb 2025', ...}"""
    days = query(f"SELECT DISTINCT day FROM ({FRAMES}) ORDER BY day")["day"]
    return {d: pd.Timestamp(d).strftime("%a %d %b %Y") for d in days}


def norm_day(value):
    """'20 Feb', '20th of February', 'Feb 20', '2025-02-20', 'the 20th', 'Thursday' -> '2025-02-20'"""
    t = str(value or "").strip().lower()
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = (re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:of\s+)?feb", t) or re.search(r"feb\w*\.?\s+(\d{1,2})\b", t)
         or re.search(r"\bthe\s+(\d{1,2})(?:st|nd|rd|th)\b", t))
    if m:
        return f"2025-02-{int(m.group(1)):02d}"
    for i, name in enumerate(WEEKDAYS):
        if re.search(rf"\b{name[:3]}(?:{name[3:]})?\b", t):
            return next((d for d in recorded_days() if pd.Timestamp(d).dayofweek == i), name)
    if re.fullmatch(r"\d{1,2}", t):                   # only a day of the month
        return f"2025-02-{int(t):02d}"
    return t or None


def norm_hour(value):
    """8, '8', '08:00', '8 am', '3 pm', '15:30' -> 8, 8, 8, 8, 15, 15; nothing -> None (the whole day)"""
    t = "" if value is None else str(value).strip().lower()
    if t in ("", "none", "null", "all", "any", "whole day", "-1"):
        return None
    m = re.match(r"(\d{1,2})(?::\d{2})?\s*([ap])?", t)
    if not m:
        raise ToolError(f"hour not understood: {value!r}")
    hour = int(m.group(1))
    if m.group(2) == "p" and hour < 12:
        hour += 12
    if m.group(2) == "a" and hour == 12:
        hour = 0
    if not 0 <= hour <= 23:
        raise ToolError(f"hour must be 0-23, got {value!r}")
    return hour


def norm_station(value):
    """'S8', 's08', 'station 8', 'O10' -> 'S08', 'S08', 'S08', 'O10'"""
    m = re.search(r"\b([so])?\s*-?\s*(\d{1,2})\b", str(value or "").lower())
    return f"{(m.group(1) or 's').upper()}{int(m.group(2)):02d}" if m else None


def norm_measure(value):
    t = str(value or "").lower()
    if t in MEASURES:
        return t
    for key, words in [("seated", r"seat|sit"), ("stations_occupied", r"occup|station"),
                       ("most_people", r"most|max|peak"), ("mean_people", r"mean|people|head|average|count|worker")]:
        if re.search(words, t):
            return key
    raise ToolError(f"unknown measure {value!r}; use one of {', '.join(MEASURES)}")


def check_day(value):
    day = norm_day(value)
    if day not in recorded_days():
        raise NoData(f"there are no recordings on {value}; the recorded days are {', '.join(recorded_days().values())}")
    return day


def hours_of(day):
    return sorted(query(f"SELECT DISTINCT hour FROM ({FRAMES}) WHERE day = :day", {"day": day})["hour"])


def time_label(hour):
    return "whole day" if hour is None else f"{hour:02d}:00-{hour + 1:02d}:00"


def no_frames(day, hour):
    hours = ", ".join(time_label(h) for h in hours_of(day))
    return NoData(f"nothing was recorded at {time_label(hour)} on {recorded_days()[day]}; recorded hours: {hours}")


# ---------- numbers ----------

def summaries(by, day=None, hour=None):
    """the four measures (not rounded) per day, per hour or per day and hour"""
    f = query(f"SELECT * FROM ({FRAMES}) WHERE (:day IS NULL OR day = :day) AND (:hour IS NULL OR hour = :hour)",
              {"day": day, "hour": hour})
    g = f.groupby(by)
    people = g["seated"].sum() + g["standing"].sum()
    return pd.DataFrame({"frames": g.size(), "mean_people": g["headcount"].mean(),
                         "most_people": g["headcount"].max(), "stations_occupied": 100 * g["occupancy"].mean(),
                         "seated": 100 * g["seated"].sum() / people.where(people > 0)}).reset_index()


def rounded(measure, value):
    """mean people to 1 decimal, the rest to whole numbers (people, %)"""
    if pd.isna(value):
        return None
    return round(float(value), 1) if measure == "mean_people" else int(round(float(value)))


def with_units(measure):
    return measure + ("_pct" if measure in ("stations_occupied", "seated") else "")


def tool(func):
    """a NoData problem becomes {'error': ...}, which the model should report as 'the data cannot answer'"""
    @functools.wraps(func)
    def wrapper(**kwargs):
        try:
            return func(**kwargs)
        except NoData as err:
            return {"error": str(err)}
    return wrapper


# ---------- the tools ----------

@tool
def list_days():
    f = query(f"SELECT day, ts, split FROM ({FRAMES})")
    f["ts"] = pd.to_datetime(f["ts"])
    days = []
    for day, g in f.groupby("day"):
        parts = [p for p in (g[g["ts"].dt.hour < 12], g[g["ts"].dt.hour >= 12]) if len(p)]
        days.append({"day": recorded_days()[day], "used_as": SPLITS[g["split"].iat[0]], "frames": len(g),
                     "recorded": " and ".join(f"{p['ts'].min():%H:%M}-{p['ts'].max():%H:%M}" for p in parts)})
    return {"days": days, "note": "one camera, one frame about every 20 seconds"}


@tool
def floor_metrics(day, hour=None):
    day, hour = check_day(day), norm_hour(hour)
    s = summaries("day", day, hour)
    if s.empty:
        raise no_frames(day, hour)
    r = s.iloc[0]
    return {"day": recorded_days()[day], "time": time_label(hour), "frames": int(r["frames"]),
            **{with_units(m): rounded(m, r[m]) for m in MEASURES}}


@tool
def station_use(day, station=None, hour=None):
    day, hour = check_day(day), norm_hour(hour)
    s = query(STATIONS, {"day": day, "hour": hour})
    if s.empty:
        raise no_frames(day, hour)
    s = s.sort_values(["occupied", "station"], ascending=[False, True])
    head = {"day": recorded_days()[day], "time": time_label(hour)}
    if str(station or "").strip().lower() not in ("", "none", "null", "all", "any"):
        sid = norm_station(station)
        row = s[s["station"] == sid]
        if row.empty:
            known = query("SELECT station, layouts FROM stations").set_index("station")["layouts"]
            if sid not in known:
                raise NoData(f"there is no station {station}; the stations are {', '.join(sorted(known.index))}")
            raise NoData(f"station {sid} is not in the layout used on {recorded_days()[day]} ({known[sid]})")
        r = row.iloc[0]
        return {**head, "station": sid, "occupied_pct": rounded("pct", r["occupied"]),
                "mean_people": round(float(r["people"]), 2), "frames": int(r["frames"])}
    ranked = [{"station": r.station, "occupied_pct": rounded("pct", r.occupied)} for r in s.itertuples()]
    return {**head, "stations": len(ranked), "most_used": ranked[:3], "least_used": ranked[::-1][:3]}


@tool
def rank_hours(day, measure="mean_people"):
    day, measure = check_day(day), norm_measure(measure)
    s = summaries("hour", day)
    s = s[s["frames"] >= MIN_FRAMES].dropna(subset=[measure])
    key = with_units(measure)

    def item(r):
        return {"time": time_label(int(r["hour"])), key: rounded(measure, r[measure])}
    return {"day": recorded_days()[day], "measure": MEASURES[measure], "hours": [item(r) for _, r in s.iterrows()],
            "highest": item(s.loc[s[measure].idxmax()]), "lowest": item(s.loc[s[measure].idxmin()])}


@tool
def compare_days(measure="mean_people"):
    measure = norm_measure(measure)
    s = summaries("day")
    key = with_units(measure)

    def item(r):
        return {"day": recorded_days()[r["day"]], key: rounded(measure, r[measure])}
    return {"measure": MEASURES[measure], "days": [item(r) for _, r in s.iterrows()],
            "highest": item(s.loc[s[measure].idxmax()]), "lowest": item(s.loc[s[measure].idxmin()])}


FUNCTIONS = {f.__name__: f for f in (list_days, floor_metrics, station_use, rank_hours, compare_days)}


def run_tool(name, args):
    """run one tool call; ToolError when the tool does not exist or the arguments do not fit"""
    if name not in FUNCTIONS:
        raise ToolError(f"there is no tool called {name!r}")
    try:
        return FUNCTIONS[name](**(args or {}))
    except TypeError as err:
        raise ToolError(f"wrong arguments for {name}: {err}") from None


# ---------- the tool list the language model sees ----------

DAY = {"type": "string", "description": "date as YYYY-MM-DD, e.g. 2025-02-20"}
HOUR = {"type": "integer", "description": "start of a one-hour period, 0-23 (8 means 08:00-09:00); "
                                          "leave out for the whole day"}
MEASURE = {"type": "string", "enum": list(MEASURES),
           "description": "; ".join(f"{k} = {v}" for k, v in MEASURES.items())}


def schema(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


TOOLS = [
    schema("list_days", "The recorded days: their date, recorded hours and number of frames.", {}),
    schema("floor_metrics", "Mean people on the floor, most people in one frame, % of stations occupied and "
                            "% of people seated, for a whole day or one hour of a day.",
           {"day": DAY, "hour": HOUR}, ["day"]),
    schema("station_use", "How often stations had someone at them. With a station id: the % of frames that "
                          "station was occupied. Without one: the most and least used stations.",
           {"day": DAY, "station": {"type": "string", "description": "station id such as S08 or O10; leave out "
                                                                     "to rank all stations"}, "hour": HOUR},
           ["day"]),
    schema("rank_hours", "One measure for every hour of a day, with the highest and the lowest hour.",
           {"day": DAY, "measure": MEASURE}, ["day", "measure"]),
    schema("compare_days", "One measure for every recorded day, with the highest and the lowest day.",
           {"measure": MEASURE}, ["measure"]),
]


# ---------- the tables pasted into the prompt of the naive baseline ----------

def data_tables():
    """the hourly, daily and station-by-day numbers as CSV text, with the same definitions as the tools"""
    def table(s):
        for m in MEASURES:
            s[m] = [rounded(m, v) for v in s[m]]
        return s.rename(columns={m: with_units(m) for m in MEASURES}).to_csv(index=False)
    st = query("""SELECT f.day, o.station, ROUND(100.0 * AVG(o.people > 0)) AS occupied_pct
                  FROM station_occupancy o JOIN frames f ON f.source = o.source AND f.frame = o.frame
                  WHERE o.source = 'model' GROUP BY f.day, o.station ORDER BY f.day, o.station""")
    st["occupied_pct"] = st["occupied_pct"].astype(int)
    return ("Per hour (hour 8 = 08:00-09:00):\n" + table(summaries(["day", "hour"]))
            + "\nPer day:\n" + table(summaries("day"))
            + "\nPer station and day (% of frames with someone at the station):\n" + st.to_csv(index=False))


if __name__ == "__main__":
    for name, args in [("list_days", {}),
                       ("floor_metrics", {"day": "2025-02-20", "hour": 8}),
                       ("floor_metrics", {"day": "Tuesday"}),
                       ("station_use", {"day": "20 Feb", "station": "S8"}),
                       ("station_use", {"day": "2025-02-20"}),
                       ("rank_hours", {"day": "2025-02-19", "measure": "mean_people"}),
                       ("compare_days", {"measure": "seated"}),
                       ("floor_metrics", {"day": "2025-02-24"}),
                       ("floor_metrics", {"day": "2025-02-20", "hour": 11}),
                       ("station_use", {"day": "2025-02-20", "station": "S40"})]:
        print(f"\n{name}({args})\n   {json.dumps(run_tool(name, args))}")