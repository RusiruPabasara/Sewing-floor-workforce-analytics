"""Streamlit dashboard for the results in data/processed/floor.db.

Tabs: Overview, Workstations, Camera, Compare days and Accuracy, plus a button that opens the assistant.
Every camera frame is blurred, and only presence and posture are shown.
"""
import io
import os
import re
import sys
import threading
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as PolygonPatch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                                   # the database and image paths are relative to the repo root
sys.path.insert(0, str(ROOT / "src"))
from db import DB, query                         # noqa: E402  (needs src on the path first)
from stations import load_stations, stations_by_period   # noqa: E402

TITLE = "Sewing Floor Analysis Dashboard"
ASSISTANT = "Sewing Floor Assistant"
SOURCE = "model"            # detector + posture model ('labels' = hand-labelled boxes, used in src/validate.py)
IMAGES = Path("data/raw/train/images")
RESULTS, FIGURES = Path("docs/results"), Path("docs/figures")
REF_FRAMES = {"old_layout": 300, "new_layout": 2000}      # background frames of the workstation map
BLUR_SIGMA = 8              # strong enough that no face can be recognised
FRAME_SECONDS = 20          # one kept frame stands for about 20 seconds

# colours: white cards on a light grey page, green for the data, orange for standing
GREEN, GREEN_DARK, GREEN_LIGHT, ORANGE = "#2e9d5f", "#1e6b43", "#e8f5ee", "#f59f00"
INK, INK_2, MUTED, RULE = "#1f2421", "#3d4540", "#6b746f", "#e3e8e5"
FONT = "Source Sans, sans-serif"                                    # the font of the rest of the page
RAMP = ["#eef6f1", "#c3e3cf", "#86c79e", "#3f9b65", "#1b5e3a"]      # light = rarely used, dark green = always
STATE_COLORS = {"empty": "#e6e9e7", "sitting": GREEN_DARK, "standing": ORANGE}
STATE_NAMES = {"empty": "empty", "seated": "sitting", "standing": "standing"}
OTHER_DAYS = "#c9cfcb"
BOX_BGR = {"seated": (113, 191, 47), "standing": (0, 159, 245)}     # boxes: green #2fbf71 sitting, orange standing

PERIODS = {"old_layout": "old layout", "pre_shift": "before the shift", "changeover": "changeover",
           "new_layout": "new layout"}
SPLITS = {"train": "training day", "val": "validation day", "test": "test day"}
PARTS = {"Morning": (0, 11), "Afternoon": (12, 23)}                  # hours; the video has two sessions a day
SUGGESTIONS = ["How many people were on the floor on average on 20 Feb at 8:00?",
               "Which station was used least on 20 Feb?",
               "Which hour was the busiest on 19 Feb?"]

CSS = """
<style>
div[data-testid="stMainBlockContainer"] {padding-top: 1.6rem; padding-bottom: 7rem; max-width: 1440px;}
header[data-testid="stHeader"] {background: transparent;}

.sf-icon {font-family: "Material Symbols Rounded"; font-weight: normal; font-style: normal; font-size: 1.2em;
          line-height: 1; vertical-align: -.2em; margin-right: .35rem; color: #2e9d5f;
          font-feature-settings: "liga"; -webkit-font-feature-settings: "liga";}
.sf-header {display: flex; justify-content: space-between; align-items: center; gap: 1rem; background: #fff;
            border-radius: 12px; border-top: 4px solid #2e9d5f; padding: 1rem 1.3rem; margin-bottom: .4rem;
            box-shadow: 0 1px 3px rgba(16, 40, 28, .08);}
.sf-brand {display: flex; align-items: center; gap: .9rem;}
.sf-logo {font-family: "Material Symbols Rounded"; font-size: 1.9rem; color: #fff; background: #2e9d5f;
          border-radius: 10px; width: 3rem; height: 3rem; display: flex; align-items: center;
          justify-content: center; font-feature-settings: "liga"; -webkit-font-feature-settings: "liga";}
.sf-title {font-size: 1.7rem; font-weight: 700; color: #1f2421; line-height: 1.15;}
.sf-sub {color: #6b746f; font-size: .92rem; margin-top: .2rem;}
.sf-tag {font-size: .8rem; color: #1e6b43; background: #e8f5ee; border-radius: 999px; padding: .3rem .8rem;
         white-space: nowrap;}
.sf-chips {display: flex; flex-wrap: wrap; gap: .4rem; margin: .1rem 0 .2rem 0;}
.sf-chip {background: #fff; border: 1px solid #e3e8e5; border-radius: 999px; padding: .15rem .75rem;
          font-size: .82rem; color: #3d4540;}
.sf-chip b {color: #1e6b43;}

.st-key-filters, div[class*="st-key-panel_"] {background: #fff; border-radius: 12px;
                                              box-shadow: 0 1px 3px rgba(16, 40, 28, .06);}
div[class*="st-key-panel_"] [data-testid="stIconMaterial"] {color: #2e9d5f;}
div[data-testid="stMetric"] {background: #fff; border-radius: 12px; box-shadow: 0 1px 3px rgba(16, 40, 28, .06);}
div[data-testid="stMetricLabel"] [data-testid="stIconMaterial"] {color: #2e9d5f;}
div[data-testid="stMetricValue"] {color: #1f2421; font-weight: 700;}

.sf-card {background: #fff; border: 1px solid #e3e8e5; border-radius: 12px; padding: .85rem 1.1rem;
          margin-bottom: .6rem; box-shadow: 0 1px 3px rgba(16, 40, 28, .06);}
.sf-card-label {font-size: .85rem; color: #3d4540;}
.sf-card-value {font-size: 1.8rem; font-weight: 700; color: #1f2421; line-height: 1.25; margin-top: .15rem;}
.sf-card-note {font-size: .8rem; color: #6b746f;}
.sf-note {background: #e8f5ee; border-left: 4px solid #2e9d5f; padding: .75rem 1rem; border-radius: 6px;
          color: #1f2421; font-size: .92rem; margin: .2rem 0 1rem 0;}
.sf-key {font-size: .85rem; color: #3d4540; line-height: 2;}
.sf-swatch {display: inline-block; width: .95rem; height: .95rem; vertical-align: -.15rem; margin-right: .4rem;
            border-radius: 3px; border: 3px solid;}
.sf-footer {color: #8a938e; font-size: .8rem; border-top: 1px solid #e3e8e5; margin-top: 2rem; padding-top: .6rem;}

.stTabs [data-baseweb="tab-list"] {gap: .3rem; background: #fff; border-radius: 12px; padding: .35rem .5rem;
                                   box-shadow: 0 1px 3px rgba(16, 40, 28, .06);}
.stTabs [data-baseweb="tab"] {height: 2.5rem; padding: 0 1rem; border-radius: 8px;}
.stTabs [data-baseweb="tab"] p {font-size: .98rem; font-weight: 600; color: #6b746f;}
.stTabs [aria-selected="true"] {background: #e8f5ee;}
.stTabs [aria-selected="true"] p, .stTabs [aria-selected="true"] [data-testid="stIconMaterial"] {color: #1e6b43;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

.st-key-chat_open {position: fixed; right: 2rem; bottom: 2rem; z-index: 1000; width: auto !important;}
.st-key-chat_open button {background: #1e6b43; color: #fff; border: 1px solid #1e6b43; border-radius: 999px;
                          padding: .75rem 1.4rem; box-shadow: 0 8px 24px rgba(16, 40, 28, .3);}
.st-key-chat_open button:hover, .st-key-chat_open button:focus:not(:active) {background: #2e9d5f; color: #fff;
                                                                              border-color: #2e9d5f;}
.st-key-chat_open button p {font-weight: 600; font-size: 1rem;}
</style>
"""

st.set_page_config(page_title=TITLE, page_icon=":material/factory:", layout="wide",
                   initial_sidebar_state="collapsed")


# ---------- reading the database (cached, so each query runs once) ----------

@st.cache_data
def load_days():
    return query("""SELECT day, MIN(split) AS split, COUNT(*) AS frames FROM frames
                    WHERE source = ? GROUP BY day ORDER BY day""", (SOURCE,))


@st.cache_data
def load_frames(day):
    """every frame of a day: time, layout period, people found and workstation occupancy
    (= stations with someone at them / stations in that layout; there are none before the shift)"""
    f = query("""SELECT f.frame, f.file, f.ts, f.hour, f.period, f.headcount, f.seated, f.standing,
                        o.stations, o.occupied
                 FROM frames f
                 LEFT JOIN (SELECT frame, COUNT(*) AS stations, SUM(people > 0) AS occupied
                            FROM station_occupancy WHERE source = ? GROUP BY frame) o ON o.frame = f.frame
                 WHERE f.source = ? AND f.day = ? ORDER BY f.ts""", (SOURCE, SOURCE, day))
    f["ts"] = pd.to_datetime(f["ts"])
    f["occupancy"] = f["occupied"] / f["stations"]
    return f


@st.cache_data
def load_station_frames(day):
    """one row per station and frame of a day: how many people were at the station"""
    return query("""SELECT o.frame, f.hour, f.period, o.station, o.people
                    FROM station_occupancy o JOIN frames f ON f.source = o.source AND f.frame = o.frame
                    WHERE o.source = ? AND f.day = ?""", (SOURCE, day))


@st.cache_data
def load_station_states(day):
    """each station in each frame of a day: 'standing' if anyone there stands, else 'seated' if anyone
    is there, else 'empty' (people found by the model; nobody is followed from one frame to the next)"""
    s = query("""SELECT o.frame, f.ts, o.station,
                        CASE WHEN SUM(d.posture = 'standing') > 0 THEN 'standing'
                             WHEN COUNT(d.station) > 0 THEN 'seated' ELSE 'empty' END AS state
                 FROM station_occupancy o
                 JOIN frames f ON f.source = o.source AND f.frame = o.frame
                 LEFT JOIN detections d ON d.source = o.source AND d.frame = o.frame AND d.station = o.station
                 WHERE o.source = ? AND f.day = ?
                 GROUP BY o.frame, o.station""", (SOURCE, day))
    s["ts"] = pd.to_datetime(s["ts"])
    return s


@st.cache_data
def load_people(frame):
    return query("SELECT x1, y1, x2, y2, posture, station FROM detections WHERE source = ? AND frame = ?",
                 (SOURCE, frame))


@st.cache_data
def stations_in(period):
    return stations_by_period(load_stations())[period]


@st.cache_data
def load_result(name):
    """a table from docs/results (made by src/validate.py and src/train_posture.py), or None if missing"""
    path = RESULTS / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def warm_up_assistant():
    """load the language model and its tool list once, in the background, when the dashboard starts:
    the first question then does not wait for the model to load (which can pass the 90 s limit)"""
    def run():
        try:
            import ollama
            from assistant.agent import KEEP_ALIVE, MODEL, OPTIONS, SYSTEM
            from assistant.tools import TOOLS
            ollama.Client(timeout=600).chat(model=MODEL, options=OPTIONS, keep_alive=KEEP_ALIVE, tools=TOOLS,
                                            messages=[{"role": "system", "content": SYSTEM},
                                                      {"role": "user", "content": "Reply with OK."}])
        except Exception:                    # Ollama not running: the assistant falls back to its fixed rules
            pass
    threading.Thread(target=run, daemon=True).start()
    return True


# ---------- numbers (same definitions as src/metrics.py) ----------

def summarise(f):
    people = f["seated"].sum() + f["standing"].sum()
    return {"frames": len(f), "headcount": f["headcount"].mean(), "headcount_max": f["headcount"].max(),
            "occupancy": f["occupancy"].mean(), "seated_share": f["seated"].sum() / people if people else np.nan}


def per_10min(f):
    out = (f.groupby(f["ts"].dt.floor("10min"))
            .agg(headcount=("headcount", "mean"), headcount_max=("headcount", "max"),
                 occupancy=("occupancy", "mean"), frames=("frame", "size"))
            .reset_index().rename(columns={"ts": "slot"}))
    out["session"] = np.where(out["slot"].dt.hour < 12, "morning", "afternoon")   # no line over the midday gap
    return out


def per_hour_sitting(f):
    h = f.groupby("hour").agg(seated=("seated", "sum"), standing=("standing", "sum")).reset_index()
    h["people"] = h["seated"] + h["standing"]
    h["seated_share"] = h["seated"] / h["people"]
    return h


def video_gaps(slots):
    """the times with no video (over 30 minutes between two 10-minute slots), shaded in the charts"""
    t = sorted(pd.to_datetime(slots["slot"]).drop_duplicates())
    gaps = [(a + pd.Timedelta(minutes=10), b) for a, b in zip(t, t[1:]) if b - a > pd.Timedelta(minutes=30)]
    g = pd.DataFrame(gaps, columns=["start", "end"])
    g["middle"] = g["start"] + (g["end"] - g["start"]) / 2
    return g


def state_bars(states):
    """join frames in a row with the same state into one bar; a gap of over 2 minutes (no video) ends a bar"""
    s = states.sort_values(["station", "ts"]).copy()
    gap = s.groupby("station")["ts"].diff() > pd.Timedelta(minutes=2)
    changed = s["state"] != s.groupby("station")["state"].shift()
    s["bar"] = (gap | changed).cumsum()
    bars = (s.groupby(["station", "bar", "state"])
             .agg(start=("ts", "first"), end=("ts", "last"), frames=("frame", "size")).reset_index())
    bars["end"] += pd.Timedelta(seconds=FRAME_SECONDS)
    bars["state"] = bars["state"].map(STATE_NAMES)
    return bars


def hour_label(h):
    return f"{int(h):02d}:00"


def pct(x):
    return "–" if pd.isna(x) else f"{x:.0%}"


# ---------- charts (one look for all: green data, light grid, grey text) ----------

def look(chart, height):
    return (chart.properties(height=height)
            .configure(font=FONT, background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK_2, titleColor=MUTED, labelFontSize=12, titleFontSize=12,
                            titleFontWeight="normal", gridColor="#edf0ee", domainColor="#c9cfcb",
                            tickColor="#c9cfcb")
            .configure_legend(labelColor=INK_2, labelFontSize=12, titleColor=MUTED))


def show(chart):
    st.altair_chart(chart, use_container_width=True, theme=None)


def time_chart(data, y, title, fmt, tooltip, height=280):
    """a green line over the day (10-minute values) with a light area under it; no-video times shaded"""
    base = alt.Chart(data).encode(x=alt.X("slot:T", title=None, axis=alt.Axis(format="%H:%M", grid=False)),
                                  y=alt.Y(f"{y}:Q", title=title, axis=alt.Axis(format=fmt), stack=None),
                                  detail="session:N")
    area = base.mark_area(color=GREEN, opacity=0.12)
    line = (base.mark_line(color=GREEN_DARK, strokeWidth=2,
                           point=alt.OverlayMarkDef(filled=True, size=26, color=GREEN_DARK))
            .encode(tooltip=tooltip))
    gaps = video_gaps(data)
    if gaps.empty:
        return look(area + line, height)
    band = alt.Chart(gaps).mark_rect(color="#f3f5f4").encode(x="start:T", x2="end:T")
    text = (alt.Chart(gaps).mark_text(color=MUTED, fontSize=12, baseline="top")
            .encode(x="middle:T", y=alt.value(8), text=alt.value("no video")))
    return look(band + text + area + line, height)


def sitting_chart(f, height=280):
    """share of people sitting each hour (green bars) and over the whole period picked (dashed line)"""
    h = per_hour_sitting(f)
    h["hour"] = h["hour"].map(hour_label)
    whole = pd.DataFrame({"share": [h["seated"].sum() / h["people"].sum()]})
    bars = (alt.Chart(h)
            .mark_bar(color=GREEN, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=26)
            .encode(x=alt.X("hour:O", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("seated_share:Q", title="People sitting", scale=alt.Scale(domain=[0, 1]),
                            axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("hour:O", title="Hour"),
                             alt.Tooltip("seated_share:Q", title="Sitting", format=".0%"),
                             alt.Tooltip("people:Q", title="People seen (all snapshots)")]))
    rule = (alt.Chart(whole).mark_rule(color=INK, strokeWidth=1.5, strokeDash=[5, 3])
            .encode(y="share:Q", tooltip=[alt.Tooltip("share:Q", title="Whole period", format=".0%")]))
    return look(bars + rule, height)


def heatmap(heat):
    return look(alt.Chart(heat)
                .mark_rect(stroke="white", strokeWidth=2)
                .encode(x=alt.X("hour:O", title=None, axis=alt.Axis(labelAngle=0, orient="top")),
                        y=alt.Y("station:N", title=None, sort=sorted(heat["station"].unique()),
                                axis=alt.Axis(labelOverlap=False)),
                        color=alt.Color("occupied_share:Q", title="In use",
                                        legend=alt.Legend(format="%", orient="bottom", gradientLength=180),
                                        scale=alt.Scale(domain=[0, 1], range=RAMP)),
                        tooltip=[alt.Tooltip("station:N", title="Workstation"),
                                 alt.Tooltip("hour:O", title="Hour"),
                                 alt.Tooltip("occupied_share:Q", title="In use", format=".0%"),
                                 alt.Tooltip("people_mean:Q", title="Average people", format=".2f"),
                                 alt.Tooltip("frames:Q", title="Snapshots")]),
                22 * heat["station"].nunique())


def timeline(bars):
    """one row per workstation over the day: empty (light grey), someone sitting (green), someone standing (orange)"""
    chart = (alt.Chart(bars)
             .mark_bar()
             .encode(x=alt.X("start:T", title=None, axis=alt.Axis(format="%H:%M")), x2="end:T",
                     y=alt.Y("station:N", title=None, sort=sorted(bars["station"].unique()),
                             scale=alt.Scale(paddingInner=0.3), axis=alt.Axis(labelOverlap=False, grid=False)),
                     color=alt.Color("state:N", title=None, legend=alt.Legend(orient="top"),
                                     scale=alt.Scale(domain=list(STATE_COLORS), range=list(STATE_COLORS.values()))),
                     tooltip=[alt.Tooltip("station:N", title="Workstation"), alt.Tooltip("state:N", title="State"),
                              alt.Tooltip("start:T", title="From", format="%H:%M:%S"),
                              alt.Tooltip("end:T", title="To", format="%H:%M:%S"),
                              alt.Tooltip("frames:Q", title="Snapshots")])
             .interactive(bind_y=False))
    return look(chart, 22 * bars["station"].nunique())


def days_chart(hourly, picked):
    """average people per hour on every day: the day picked at the top in green, the others in light grey"""
    hourly = hourly.assign(line=hourly["day"] + " " + hourly["session"])
    hours = alt.Axis(tickMinStep=1, labelExpr="(datum.value < 10 ? '0' : '') + datum.value + ':00'")
    base = alt.Chart(hourly).encode(
        x=alt.X("hour:Q", title=None, scale=alt.Scale(domain=[6, 17]), axis=hours),
        y=alt.Y("headcount:Q", title="Average people on the floor"), detail="line:N",
        tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("hour:Q", title="Hour"),
                 alt.Tooltip("headcount:Q", title="Average people", format=".1f")])
    others = (base.transform_filter(alt.datum.day != picked)
              .mark_line(color=OTHER_DAYS, strokeWidth=1.5, point=alt.OverlayMarkDef(color=OTHER_DAYS, size=22)))
    chosen = (base.transform_filter(alt.datum.day == picked)
              .mark_line(color=GREEN_DARK, strokeWidth=3, point=alt.OverlayMarkDef(color=GREEN_DARK, size=50)))
    end = hourly[hourly["day"] == picked].sort_values("hour").tail(1)
    label = (alt.Chart(end).mark_text(align="left", dx=8, fontSize=12, fontWeight="bold", color=GREEN_DARK)
             .encode(x="hour:Q", y="headcount:Q", text="day:N"))
    return look(others + chosen + label, 320)


def frame_file(frame):
    return next(IMAGES.glob(f"frame_{frame}_jpg*.jpg"))


@st.cache_data
def station_map(shares, layout):
    """blurred grey reference frame with each workstation shaded green by how often someone was at it (PNG)"""
    polygons = {s["id"]: s["polygon"] for s in load_stations()}
    img = cv2.cvtColor(cv2.imread(str(frame_file(REF_FRAMES[layout]))), cv2.COLOR_BGR2GRAY)
    img = cv2.GaussianBlur(img, (0, 0), 12)
    img = (0.45 * img + 0.55 * 255).astype(np.uint8)          # light grey, so the workstations stand out
    cmap = LinearSegmentedColormap.from_list("in_use", RAMP)

    fig = Figure(figsize=(9.6, 6.0))
    ax = fig.subplots()
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for station, share in shares.items():
        poly = polygons[station]
        ax.add_patch(PolygonPatch(poly, closed=True, facecolor=cmap(share), edgecolor=INK, lw=0.7))
        cx, cy = np.mean(poly, axis=0)
        ax.text(cx, cy, f"{station}\n{share:.0%}", ha="center", va="center", fontsize=6.5, linespacing=1.1,
                color="white" if share > 0.55 else INK, fontweight="bold")
    ax.axis("off")
    bar = fig.colorbar(ScalarMappable(Normalize(0, 1), cmap), ax=ax, orientation="horizontal",
                       fraction=0.04, pad=0.02, format=PercentFormatter(1))
    bar.set_label("share of snapshots with someone at the workstation", fontsize=8, color=MUTED)
    bar.ax.tick_params(labelsize=7, colors=MUTED)
    bar.outline.set_edgecolor(RULE)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    return buf.getvalue()


@st.cache_data
def frame_image(frame, file, period):
    """one camera frame, blurred and partly faded to grey, with the workstations and the people found
    (green box = sitting, orange box = standing, dot = foot point)"""
    img = cv2.GaussianBlur(cv2.imread(str(IMAGES / file)), (0, 0), BLUR_SIGMA)
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    img = cv2.addWeighted(img, 0.45, grey, 0.55, 0)                 # less colour, so the boxes stand out
    people = load_people(frame)
    occupied = set(people["station"].dropna())

    shade = img.copy()
    for s in stations_in(period):
        if s["id"] in occupied:
            cv2.fillPoly(shade, [np.array(s["polygon"], np.int32)], (255, 255, 255))
    img = cv2.addWeighted(shade, 0.3, img, 0.7, 0)                 # workstations in use a bit lighter
    for s in stations_in(period):
        pts = np.array(s["polygon"], np.int32)
        cv2.polylines(img, [pts], True, (210, 210, 210), 1)
        cx, cy = pts.mean(axis=0).astype(int)
        for color, width in [((40, 40, 40), 5), ((255, 255, 255), 2)]:      # white text with a dark edge
            cv2.putText(img, s["id"], (cx - 18, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, width)

    for p in people.itertuples():
        color = BOX_BGR.get(p.posture, (170, 170, 170))
        corners = (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2))
        cv2.rectangle(img, *corners, (35, 35, 35), 8)             # thin dark edge: the box shows on any background
        cv2.rectangle(img, *corners, color, 5)
        foot = (int((p.x1 + p.x2) / 2), int(p.y2))
        cv2.circle(img, foot, 9, (35, 35, 35), -1)
        cv2.circle(img, foot, 6, color, -1)
    img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- page parts ----------

def html(text):
    st.markdown(text, unsafe_allow_html=True)


def icon(name):
    return f'<span class="sf-icon">{name}</span>'


def card(label, value, note="", icon_name=None):
    html(f'<div class="sf-card"><div class="sf-card-label">{icon(icon_name) if icon_name else ""}{label}</div>'
         f'<div class="sf-card-value">{value}</div><div class="sf-card-note">{note}</div></div>')


def panel(title, how="", icon_name="insights"):
    """a white card with an icon, a title and one line on how to read what is inside"""
    box = st.container(border=True, key="panel_" + re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_"))
    box.markdown(f"**:material/{icon_name}: {title}**")
    if how:
        box.caption(how)
    return box


def header():
    html(f'<div class="sf-header"><div class="sf-brand"><span class="sf-logo">factory</span><div>'
         f'<div class="sf-title">{TITLE}</div>'
         '<div class="sf-sub">People, sitting and standing, and workstation use on one sewing floor · '
         'one CCTV camera · 17–21 Feb 2025</div></div></div>'
         f'<div class="sf-tag">{icon("lock")}Blurred video · nobody is identified</div></div>')


def filters(days):
    """the filter bar: day, part of the day and time window (frames before the shift are always left out)"""
    names = {d.day: f"{pd.Timestamp(d.day):%a %d %b}" for d in days.itertuples()}
    box = st.container(border=True, key="filters")
    c_day, c_part, c_time = box.columns([2.2, 2.4, 3.6], vertical_alignment="bottom")

    test_day = list(days["split"]).index("test") if "test" in set(days["split"]) else 0
    day = c_day.selectbox(":material/calendar_today: Day", list(days["day"]), index=test_day, format_func=names.get)
    frames = load_frames(day)
    frames = frames[frames["period"] != "pre_shift"]

    here = [p for p, (a, b) in PARTS.items() if frames["hour"].between(a, b).any()]
    options = (["Whole day"] if len(here) > 1 else []) + here
    with c_part:
        part = st.segmented_control(":material/wb_sunny: Part of the day", options, default=options[0],
                                    key=f"part_{day}") or options[0]
    if part in PARTS:
        frames = frames[frames["hour"].between(*PARTS[part])]

    first, last = int(frames["hour"].min()), int(frames["hour"].max()) + 1
    with c_time:
        if last - first > 1:
            hours = st.slider(":material/schedule: Time window", first, last, (first, last), format="%d:00",
                              key=f"hours_{day}_{part}")
        else:
            hours = (first, last)
            st.text_input(":material/schedule: Time window", f"{first:02d}:00–{last:02d}:00", disabled=True)
    frames = frames[frames["hour"].between(hours[0], hours[1] - 1)]
    return day, names[day], frames


def chips(day_name, split, f):
    layouts = ", ".join(PERIODS[p] for p in PERIODS if p in set(f["period"]))
    items = [f"<b>{day_name} 2025</b>", SPLITS[split], layouts, f"{f['ts'].min():%H:%M}–{f['ts'].max():%H:%M}",
             f"{len(f)} snapshots · one every ~20 s"]
    html('<div class="sf-chips">' + "".join(f'<span class="sf-chip">{i}</span>' for i in items) + "</div>")


def kpi_cards(f):
    k, slots, sitting = summarise(f), per_10min(f), per_hour_sitting(f)
    cols = st.columns(4)
    cols[0].metric(":material/groups: Average people on the floor", f"{k['headcount']:.1f}", border=True,
                   chart_data=slots["headcount"].round(1).tolist(), chart_type="area",
                   help="Average number of people seen in one camera snapshot (one every ~20 s). "
                        "The small chart shows it through the period, every 10 minutes.")
    cols[1].metric(":material/trending_up: Busiest moment", f"{k['headcount_max']:.0f} people", border=True,
                   chart_data=slots["headcount_max"].tolist(), chart_type="bar",
                   help="The most people seen in one snapshot.")
    cols[2].metric(":material/chair: Workstations in use", pct(k["occupancy"]), border=True,
                   chart_data=slots["occupancy"].dropna().round(3).tolist(), chart_type="area",
                   help="Share of the workstations with someone at them, on average.")
    cols[3].metric(":material/event_seat: People sitting", pct(k["seated_share"]), border=True,
                   chart_data=sitting["seated_share"].round(3).tolist(), chart_type="bar",
                   help="Share of the people seen who were sitting (the rest were standing), each hour.")


def overview_tab(f):
    slots = per_10min(f)
    with panel("Average people on the floor", "Every 10 minutes. Point at a dot to see the numbers; the grey "
               "area had no video.", "groups"):
        tip = [alt.Tooltip("slot:T", title="From", format="%H:%M"),
               alt.Tooltip("headcount:Q", title="Average people", format=".1f"),
               alt.Tooltip("headcount_max:Q", title="Most people"), alt.Tooltip("frames:Q", title="Snapshots")]
        show(time_chart(slots, "headcount", "People", "d", tip))

    left, right = st.columns(2)
    with left:
        with panel("Workstations in use", "Share of the workstations with someone at them, every 10 minutes.",
                   "chair"):
            occ = slots.dropna(subset=["occupancy"])
            tip = [alt.Tooltip("slot:T", title="From", format="%H:%M"),
                   alt.Tooltip("occupancy:Q", title="Workstations in use", format=".0%")]
            show(time_chart(occ, "occupancy", "Workstations in use", "%", tip, height=260))
    with right:
        with panel("People sitting", f"Share of the people seen who were sitting, each hour. Dashed line = the "
                   f"whole period ({pct(summarise(f)['seated_share'])}).", "event_seat"):
            show(sitting_chart(f, height=260))


def stations_tab(f, day):
    sf = load_station_frames(day)
    sf = sf[sf["frame"].isin(f["frame"])].assign(occupied=lambda d: d["people"] > 0)
    per_station = (sf.groupby("station").agg(occupied_share=("occupied", "mean"), people_mean=("people", "mean"),
                                             frames=("frame", "size")).reset_index())
    heat = (sf.groupby(["station", "hour"]).agg(occupied_share=("occupied", "mean"),
                                                people_mean=("people", "mean"), frames=("frame", "size"))
              .reset_index())
    heat["hour"] = heat["hour"].map(hour_label)
    layout = "old_layout" if (f["period"] == "old_layout").mean() > 0.5 else "new_layout"

    left, right = st.columns([3, 2])
    with left:
        with panel("Workstation map", "How often someone was at each workstation. Darker green = more often.",
                   "map"):
            st.image(station_map(per_station.set_index("station")["occupied_share"], layout), width="stretch")
    with right:
        with panel("Workstations hour by hour", "Each square = one workstation in one hour. Darker green = in "
                   "use more often. Point at a square for the numbers.", "grid_on"):
            show(heatmap(heat))

    states = load_station_states(day)
    bars = state_bars(states[states["frame"].isin(f["frame"])])
    with panel("Workstation timeline", "Each row is one workstation through the day: empty, someone sitting or "
               "someone standing. Scroll on the chart to zoom into the time, drag to move, double-click to reset.",
               "timeline"):
        show(timeline(bars))
        st.caption("Standing = at least one person standing at the workstation in that snapshot. Nobody is "
                   "followed from one snapshot to the next (they are about 20 s apart and no IDs are kept), so a "
                   "bar shows that someone was there, never who. Gaps = no video.")
    with st.expander("Table: every workstation"):
        st.dataframe(per_station, hide_index=True, column_config={
            "station": st.column_config.TextColumn("Workstation"),
            "occupied_share": st.column_config.NumberColumn("In use", format="percent"),
            "people_mean": st.column_config.NumberColumn("Average people", format="%.2f"),
            "frames": st.column_config.NumberColumn("Snapshots")})


def camera_tab(f):
    times = dict(zip(f["frame"], f["ts"].dt.strftime("%H:%M:%S")))
    options = list(times)
    with st.container(border=True, key="panel_camera_time"):
        frame = st.select_slider(":material/schedule: Time of the snapshot", options,
                                 value=options[len(options) // 2], format_func=times.get)
    row = f[f["frame"] == frame].iloc[0]

    left, right = st.columns([4, 1])
    with left:
        with st.container(border=True, key="panel_camera_image"):
            st.image(frame_image(frame, row["file"], row["period"]), width="stretch")
    with right:
        card("Snapshot", f"{row['ts']:%H:%M:%S}", f"{row['ts']:%d %b} · {PERIODS[row['period']]}", "photo_camera")
        card("People seen", int(row["headcount"]), f"{row['seated']} sitting · {row['standing']} standing", "groups")
        card("Workstations in use", "–" if pd.isna(row["stations"])
             else f"{int(row['occupied'])} of {int(row['stations'])}", "in this snapshot", "chair")
        html('<div class="sf-key">'
             '<span class="sf-swatch" style="border-color:#2fbf71"></span>sitting<br>'
             '<span class="sf-swatch" style="border-color:#f59f00"></span>standing<br>'
             '● foot point (decides the workstation)<br>lighter area = workstation in use</div>')
        st.caption("The video is blurred so nobody can be recognised. Sitting or standing is the model's guess: on "
               "hand-checked test photos about 1 in 5 standing people were shown as sitting, and about 1 in 30 "
               "sitting people as standing. The count in one snapshot can be off by 1-2 people.")


def compare_tab(days, picked_day):
    rows, hourly = [], []
    for d in days.itertuples():
        f = load_frames(d.day)
        f = f[f["period"] != "pre_shift"]
        label = f"{pd.Timestamp(d.day):%a %d %b}"
        rows.append({"Day": label, "Used as": SPLITS[d.split],
                     "Layout": ", ".join(PERIODS[p] for p in PERIODS if p in set(f["period"])),
                     "Time": f"{f['ts'].min():%H:%M}–{f['ts'].max():%H:%M}", **summarise(f)})
        h = f.groupby("hour").agg(headcount=("headcount", "mean"), frames=("frame", "size")).reset_index()
        hourly.append(h[h["frames"] >= 10].assign(day=label))     # skip an hour with only a frame or two
    table = pd.DataFrame(rows)
    hourly = pd.concat(hourly)
    hourly["session"] = np.where(hourly["hour"] < 12, "morning", "afternoon")
    picked = f"{pd.Timestamp(picked_day):%a %d %b}"

    with panel("Average people on the floor, day by day", f"Each hour. Green = {picked} (the day picked at the "
               "top); grey = the other days. Point at a line to see its day.", "calendar_month"):
        show(days_chart(hourly, picked))
    with panel("Whole days", "All five days side by side.", "table_chart"):
        st.dataframe(table, hide_index=True, column_config={
            "frames": st.column_config.NumberColumn("Snapshots"),
            "headcount": st.column_config.NumberColumn("Average people", format="%.1f"),
            "headcount_max": st.column_config.NumberColumn("Most people"),
            "occupancy": st.column_config.NumberColumn("Workstations in use", format="percent"),
            "seated_share": st.column_config.NumberColumn("Sitting", format="percent")})


def check_section(title, icon_name, sentence, table=None, figure=None, figure_sentence=None):
    """one part of the Accuracy tab: a heading, one plain sentence, a figure and the table behind it"""
    with panel(title, icon_name=icon_name):
        st.markdown(sentence)
        if figure and (FIGURES / f"{figure}.png").exists():
            st.image(str(FIGURES / f"{figure}.png"), width=760)
            st.caption(figure_sentence)
        if table is not None:
            with st.expander("Table"):
                st.dataframe(table, hide_index=True)


def missing(name):
    st.caption(f"docs/results/{name}.csv not found: run src/validate.py (and src/train_posture.py) first.")


def accuracy_tab():
    html('<div class="sf-note"><b>How the numbers were checked.</b> In the snapshots, people were also boxed by '
         'hand: the answer key. The system learned only from 17–19 Feb. The hand-made boxes of <b>20 Feb (test '
         'day)</b> and <b>21 Feb (validation day)</b> were <b>never used for learning</b>: 21 Feb only helped '
         'choose settings and 20 Feb was kept aside for this final check. The numbers here are for 20 Feb.</div>')
    h, o = load_result("validation_headcount"), load_result("validation_occupancy")
    b, c = load_result("validation_by_station"), load_result("validation_coverage")
    p, s = load_result("posture_results"), load_result("validation_seated")

    cols = st.columns(4)                                       # the four headline numbers first
    if h is not None:
        t = h.set_index("split").loc["test"]
        with cols[0]:
            card("Counting people", f"±{t['MAE per frame']:.1f} people",
                 f"off per snapshot, on average · a simple guess: ±{t['baseline MAE (training-day mean)']:.1f}",
                 "groups")
    if o is not None:
        t = o[o["split"] == "test"]
        pipe = t[t["method"].str.startswith("pipeline")].iloc[0]
        base = t[t["method"].str.startswith("baseline")].iloc[0]
        with cols[1]:
            card("Is a workstation in use?", f"{pipe['accuracy']:.0%} right",
                 f"a simple guess: {base['accuracy']:.0%} right", "chair")
    if p is not None:
        final = p[p["method"].str.startswith("final")].iloc[0]
        rule = p[p["method"] == "box rule"].iloc[0]
        with cols[2]:
            card("Sitting or standing?", f"{final['test accuracy']:.0%} right",
                 f"a simple box-shape rule: {rule['test accuracy']:.0%} right", "accessibility_new")
    if s is not None:
        hand = s[s["source"].str.startswith("hand")].iloc[0]
        allp = s[s["source"].str.contains("all detected")].iloc[0]
        lo, hi = (float(x) for x in str(hand["95% CI"]).split("-"))
        with cols[3]:
            card("Share of people sitting", f"{allp['seated share']:.0%}",
                 f"checked by hand: {hand['seated share']:.0%} (likely {lo:.0%}–{hi:.0%})", "event_seat")

    if h is None:
        missing("validation_headcount")
    else:
        t = h.set_index("split").loc["test"]
        check_section(
            "Counting people", "groups",
            f"On 20 Feb the count is off by **{t['MAE per frame']:.1f} people per snapshot** on average, and "
            f"{t['within 2 people']:.0%} of the snapshots are within 2 people of the hand count. Averaged over 10 "
            f"minutes it is off by only **{t['MAE per 10 min']:.1f}**. Guessing the usual number from the "
            f"training days would be off by {t['baseline MAE (training-day mean)']:.1f}.",
            h, "validation_headcount",
            f"Blue = the system, orange = counted by hand: the system follows the hand count all day, slightly "
            f"above it ({t['bias (model - labels)']:+.1f} people per snapshot on average).")

    if o is None:
        missing("validation_occupancy")
    else:
        t = o[o["split"] == "test"]
        pipe = t[t["method"].str.startswith("pipeline")].iloc[0]
        base = t[t["method"].str.startswith("baseline")].iloc[0]
        check_section(
            "Is a workstation in use?", "chair",
            f"For every workstation in every snapshot, the system is right **{pipe['accuracy']:.0%}** of the time "
            f"(F1 score {pipe['F1']:.2f}); always guessing each workstation's usual state is right "
            f"{base['accuracy']:.0%} of the time (F1 {base['F1']:.2f}). Over an hour, the share of time a "
            f"workstation is in use is off by about {100 * pipe['hourly occupancy MAE']:.0f} percentage points.", o)

    if b is None:
        missing("validation_by_station")
    else:
        weak = b.nsmallest(3, "F1")
        far = weak[weak["person height (px)"] < 96]["station"].tolist()
        check_section(
            "Workstation by workstation", "grid_on",
            f"{(b['F1'] >= 0.9).sum()} of {len(b)} workstations reach an F1 score of 0.9 or more. The weakest are "
            + ", ".join(f"{r.station} ({r.F1:.2f})" for r in weak.itertuples())
            + f", all in use in under {weak['occupied (labels)'].max():.0%} of the snapshots"
            + (f"; {' and '.join(far)} are also far from the camera." if far else "."),
            b, "validation_stations",
            "Each dot is one workstation: rarely used ones (left) and far ones (open circles) are hard, busy "
            "workstations near the camera are almost always right.")

    if c is None:
        missing("validation_coverage")
    else:
        low = c["foot y (px)"].str.split("-").str[0].astype(int)

        def at_station(rows):
            return (rows["people"] * rows["at_a_station"]).sum() / rows["people"].sum()
        check_section(
            "Which people the workstations cover", "visibility",
            f"In the front of the image, **{at_station(c[low >= 450]):.0%}** of the people boxed by hand stand or "
            f"sit inside a drawn workstation, but only **{at_station(c[(low >= 250) & (low < 450)]):.0%}** in the "
            f"middle rows, where no workstations were drawn. So the workstation numbers describe the drawn "
            f"workstations, not every worker; the headcount still counts everyone.", c)

    if p is None:
        missing("posture_results")
    else:
        final = p[p["method"].str.startswith("final")].iloc[0]
        rule = p[p["method"] == "box rule"].iloc[0]
        check_section(
            "Sitting or standing?", "accessibility_new",
            f"On people from 20 Feb checked by hand, the system is right **{final['test accuracy']:.0%}** of the "
            f"time (macro-F1 {final['test macro-F1']:.2f}, likely range {final['macro-F1 95% CI']}); a simple rule "
            f"on the shape of the box is right {rule['test accuracy']:.0%} (macro-F1 {rule['test macro-F1']:.2f}).",
            p, "posture_confusion",
            "Rows = the hand check, columns = what the system said: the diagonal holds the right answers, the "
            "other two boxes the mistakes.")

    if s is None:
        missing("validation_seated")
    else:
        hand = s[s["source"].str.startswith("hand")].iloc[0]
        allp = s[s["source"].str.contains("all detected")].iloc[0]
        tall = s[s["source"].str.contains("96 px")].iloc[0]
        lo, hi = (float(x) for x in str(hand["95% CI"]).split("-"))
        inside = lo <= allp["seated share"] <= hi and lo <= tall["seated share"] <= hi
        check_section(
            "Share of people sitting", "event_seat",
            f"The system says **{allp['seated share']:.0%}** of people sit on 20 Feb ({tall['seated share']:.0%} "
            f"for people near the camera); people checked by hand say **{hand['seated share']:.0%}** (likely "
            f"between {lo:.0%} and {hi:.0%}), so the system is {'inside' if inside else 'outside'} that range.", s)


# ---------- the assistant (opened by the round button, bottom right) ----------

def how_answered(method, seconds):
    """a plain line under each answer (the technical reason shows when pointing at the (?) icon)"""
    if method.startswith("agent"):
        return f"Answered by the assistant from the database · {seconds:.0f} s"
    if method.startswith("scope rule"):
        return "Outside what this data can answer"
    return f"Answered by the fixed question rules (the assistant was too slow or unsure) · {seconds:.0f} s"


def show_message(msg):
    avatar = ":material/person:" if msg["role"] == "user" else ":material/smart_toy:"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["text"])
        if msg.get("method"):
            st.caption(how_answered(msg["method"], msg["seconds"]), help=msg["method"])


def ask_later(question):
    st.session_state["asked"] = question


@st.dialog(ASSISTANT, width="large")
def chat_window():
    try:
        from assistant.agent import ask      # the assistant in src/assistant
    except ImportError as err:
        st.caption(f"The assistant is not available ({err}).")
        return
    history = st.session_state.setdefault("chat", [])     # kept while the browser tab stays open
    top = st.container()
    box = st.container(height=420, border=True)
    question = st.chat_input("Ask about people, workstations or sitting on 17–21 Feb 2025")
    question = question or st.session_state.pop("asked", None)
    with box:
        show_message({"role": "assistant", "text": f"Hi, I am the {ASSISTANT}. Ask me how many people were on "
                      "the floor, how the workstations were used or how many people sat, on any day from 17 to 21 "
                      "Feb 2025. I answer from the database only: I cannot see the video or tell who anyone is."})
        for msg in history:
            show_message(msg)
        if question:
            asked = {"role": "user", "text": question}
            show_message(asked)
            with st.spinner("Thinking (on this computer, an answer can take up to a minute)..."):
                reply = ask(question)
            answer = {"role": "assistant", "text": reply["answer"], "method": reply["method"],
                      "seconds": reply["seconds"]}
            show_message(answer)
            history += [asked, answer]
    with top:
        if history:
            st.button("Clear the chat", icon=":material/delete:", type="tertiary", on_click=history.clear)
        else:
            st.caption("Try one of these:")
            cols = st.columns(len(SUGGESTIONS))
            for col, q in zip(cols, SUGGESTIONS):
                col.button(q, key=f"suggest_{q}", on_click=ask_later, args=(q,), width="stretch")


# ---------- the page ----------

def page():
    header()
    if not DB.exists():
        st.error(f"No database at {DB}. Run the pipeline first: .venv/Scripts/python src/run_pipeline.py")
        return
    days = load_days()
    day, day_name, f = filters(days)
    if f.empty:
        st.warning("No snapshots for these filters.")
        return
    chips(day_name, days.set_index("day").loc[day, "split"], f)
    kpi_cards(f)

    tabs = st.tabs([":material/dashboard: Overview", ":material/chair: Workstations", ":material/videocam: Camera",
                    ":material/calendar_month: Compare days", ":material/verified: Accuracy"])
    with tabs[0]:
        overview_tab(f)
    with tabs[1]:
        stations_tab(f, day)
    with tabs[2]:
        camera_tab(f)
    with tabs[3]:
        compare_tab(days, day)
    with tabs[4]:
        accuracy_tab()
    html('<div class="sf-footer">Counts people and whether they sit or stand only: it does not identify anyone '
         'or measure how much anyone produces. The video is blurred.</div>')


html(CSS)
warm_up_assistant()
page()
if st.button("Ask the assistant", key="chat_open", icon=":material/smart_toy:"):
    chat_window()