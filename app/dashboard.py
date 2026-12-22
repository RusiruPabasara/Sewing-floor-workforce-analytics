"""Dashboard of the sewing-floor results in data/processed/floor.db, built with Streamlit.

For the day picked in the sidebar it shows
  KPI tiles      mean and highest number of people, share of stations occupied, share of people seated
  Over the day   people on the floor and stations occupied per 10 minutes, seated share per hour
  Stations       a floor map, a station x hour heatmap and a timeline of each station (empty / seated / standing)
  Frames         one camera frame with the people found, their posture and the stations
  All days       the five days side by side
  Model check    how close the pipeline is to the hand labels (from src/validate.py and src/train_posture.py)
  Ask the data   questions in plain English, answered by the assistant (src/assistant)
The numbers use the same definitions as src/metrics.py. The dashboard only reads the database.
Every camera frame is blurred so nobody can be recognised. It measures presence and posture only,
never how much a person produces, and it never follows a person from frame to frame.

Run from the repo root:
    .venv/Scripts/streamlit run app/dashboard.py
"""
import io
import os
import sys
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

SOURCE = "model"            # detector + posture model ('labels' = hand-labelled boxes, only for checking)
IMAGES = Path("data/raw/train/images")
RESULTS, FIGURES = Path("docs/results"), Path("docs/figures")
REF_FRAMES = {"old_layout": 300, "new_layout": 2000}      # background frames of the station map
BLUR_SIGMA = 8              # strong enough that no face can be recognised
FRAME_SECONDS = 20          # one kept frame stands for about 20 seconds
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c2c2c2"
RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # light = rarely occupied, dark = always
SERIES = {"pipeline": BLUE, "hand labels": ORANGE}
STATE_COLORS = {"empty": "#e7e7e7", "seated": BLUE, "standing": ORANGE}
DAY_COLORS = [BLUE, ORANGE, "#00b894", "#f2a600", "#ee7fac"]    # fixed order, one colour per day
POSTURE_BGR = {"seated": (224, 125, 37), "standing": (48, 114, 244)}   # BLUE and ORANGE for OpenCV
PERIODS = {"old_layout": "old layout", "pre_shift": "before the shift", "changeover": "changeover",
           "new_layout": "new layout"}
SPLITS = {"train": "training day", "val": "validation day", "test": "test day"}
HAND_LABELS = "Show the hand labels (answer key, not used for training)"

st.set_page_config(page_title="Sewing floor analytics", layout="wide")


# ---------- reading the database (cached, so each query runs once) ----------

@st.cache_data
def load_days():
    return query("""SELECT day, MIN(split) AS split, COUNT(*) AS frames FROM frames
                    WHERE source = ? GROUP BY day ORDER BY day""", (SOURCE,))


@st.cache_data
def load_frames(day, source=SOURCE):
    """every frame of a day: time, layout period, people found and station occupancy
    (= stations with someone at them / stations in that layout; there are none before the shift)"""
    f = query("""SELECT f.frame, f.file, f.ts, f.hour, f.period, f.headcount, f.seated, f.standing,
                        o.stations, o.occupied
                 FROM frames f
                 LEFT JOIN (SELECT frame, COUNT(*) AS stations, SUM(people > 0) AS occupied
                            FROM station_occupancy WHERE source = ? GROUP BY frame) o ON o.frame = f.frame
                 WHERE f.source = ? AND f.day = ? ORDER BY f.ts""", (source, source, day))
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
def load_people(frame, source):
    return query("SELECT x1, y1, x2, y2, posture, station FROM detections WHERE source = ? AND frame = ?",
                 (source, frame))


@st.cache_data
def stations_in(period):
    return stations_by_period(load_stations())[period]


@st.cache_data
def load_result(name):
    """a table from docs/results (made by src/validate.py and src/train_posture.py), or None if missing"""
    path = RESULTS / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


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


def state_bars(states):
    """join frames in a row with the same state into one bar; a gap of over 2 minutes (no video) ends a bar"""
    s = states.sort_values(["station", "ts"]).copy()
    gap = s.groupby("station")["ts"].diff() > pd.Timedelta(minutes=2)
    changed = s["state"] != s.groupby("station")["state"].shift()
    s["bar"] = (gap | changed).cumsum()
    bars = (s.groupby(["station", "bar", "state"])
             .agg(start=("ts", "first"), end=("ts", "last"), frames=("frame", "size")).reset_index())
    bars["end"] += pd.Timedelta(seconds=FRAME_SECONDS)
    return bars


def hour_label(h):
    return f"{int(h):02d}:00"


# ---------- charts ----------

def time_chart(data, y, title, fmt, tooltip):
    """one line per series over the day (10-minute values); hover a point for its numbers"""
    many = data["series"].nunique() > 1
    color = alt.Color("series:N", title=None, scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())),
                      legend=alt.Legend(orient="top") if many else None)
    return (alt.Chart(data)
            .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=40))
            .encode(x=alt.X("slot:T", title=None, axis=alt.Axis(format="%H:%M")),
                    y=alt.Y(f"{y}:Q", title=title, axis=alt.Axis(format=fmt)),
                    color=color, detail="session:N", tooltip=tooltip)
            .properties(height=260))


def seated_chart(f):
    h = f.groupby("hour").agg(seated=("seated", "sum"), standing=("standing", "sum")).reset_index()
    h["people"] = h["seated"] + h["standing"]
    h["seated_share"] = h["seated"] / h["people"]
    h["hour"] = h["hour"].map(hour_label)
    return (alt.Chart(h)
            .mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28)
            .encode(x=alt.X("hour:O", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("seated_share:Q", title="People seated", scale=alt.Scale(domain=[0, 1]),
                            axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("hour:O", title="Hour"),
                             alt.Tooltip("seated_share:Q", title="Seated", format=".0%"),
                             alt.Tooltip("people:Q", title="People seen (all frames)")])
            .properties(height=260))


def heatmap(heat):
    return (alt.Chart(heat)
            .mark_rect(stroke="white", strokeWidth=2)
            .encode(x=alt.X("hour:O", title=None, axis=alt.Axis(labelAngle=0, orient="top")),
                    y=alt.Y("station:N", title=None, sort=sorted(heat["station"].unique()),
                            axis=alt.Axis(labelOverlap=False)),
                    color=alt.Color("occupied_share:Q", title="Occupied", legend=alt.Legend(format="%"),
                                    scale=alt.Scale(domain=[0, 1], range=RAMP)),
                    tooltip=[alt.Tooltip("station:N", title="Station"), alt.Tooltip("hour:O", title="Hour"),
                             alt.Tooltip("occupied_share:Q", title="Occupied", format=".0%"),
                             alt.Tooltip("people_mean:Q", title="Mean people", format=".2f"),
                             alt.Tooltip("frames:Q", title="Frames")])
            .properties(height=22 * heat["station"].nunique()))


def timeline(bars):
    """one row per station over the day: empty (grey), someone seated (blue), someone standing (orange)"""
    return (alt.Chart(bars)
            .mark_bar()
            .encode(x=alt.X("start:T", title=None, axis=alt.Axis(format="%H:%M")), x2="end:T",
                    y=alt.Y("station:N", title=None, sort=sorted(bars["station"].unique()),
                            scale=alt.Scale(paddingInner=0.25), axis=alt.Axis(labelOverlap=False)),
                    color=alt.Color("state:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=list(STATE_COLORS), range=list(STATE_COLORS.values()))),
                    tooltip=[alt.Tooltip("station:N", title="Station"), alt.Tooltip("state:N", title="State"),
                             alt.Tooltip("start:T", title="From", format="%H:%M:%S"),
                             alt.Tooltip("end:T", title="To", format="%H:%M:%S"),
                             alt.Tooltip("frames:Q", title="Frames")])
            .properties(height=22 * bars["station"].nunique())
            .interactive(bind_y=False))


def frame_file(frame):
    return next(IMAGES.glob(f"frame_{frame}_jpg*.jpg"))


@st.cache_data
def station_map(shares, layout):
    """blurred reference frame with each station coloured by how often someone was at it (PNG bytes)"""
    polygons = {s["id"]: s["polygon"] for s in load_stations()}
    img = cv2.imread(str(frame_file(REF_FRAMES[layout])))
    img = cv2.GaussianBlur(img, (0, 0), 12)
    img = (0.55 * img + 0.45 * 255).astype(np.uint8)          # lighter, so the stations stand out
    cmap = LinearSegmentedColormap.from_list("occupied", RAMP)

    fig = Figure(figsize=(9.6, 6.0))
    ax = fig.subplots()
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for station, share in shares.items():
        poly = polygons[station]
        ax.add_patch(PolygonPatch(poly, closed=True, facecolor=cmap(share), edgecolor="white", lw=1, alpha=0.9))
        cx, cy = np.mean(poly, axis=0)
        ax.text(cx, cy, f"{station}\n{share:.0%}", ha="center", va="center", fontsize=6.5, linespacing=1.1,
                color="white" if share > 0.5 else "#191919")
    ax.axis("off")
    bar = fig.colorbar(ScalarMappable(Normalize(0, 1), cmap), ax=ax, orientation="horizontal",
                       fraction=0.04, pad=0.02, format=PercentFormatter(1))
    bar.set_label("share of frames with someone at the station", fontsize=8, color="#666666")
    bar.ax.tick_params(labelsize=7, colors="#666666")
    bar.outline.set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    return buf.getvalue()


@st.cache_data
def frame_image(frame, file, period, with_labels):
    """one camera frame, blurred, with the stations and the people found (seated blue, standing orange)"""
    img = cv2.GaussianBlur(cv2.imread(str(IMAGES / file)), (0, 0), BLUR_SIGMA)
    people = load_people(frame, SOURCE)
    occupied = set(people["station"].dropna())

    shade = img.copy()
    for s in stations_in(period):
        if s["id"] in occupied:
            cv2.fillPoly(shade, [np.array(s["polygon"], np.int32)], (255, 255, 255))
    img = cv2.addWeighted(shade, 0.3, img, 0.7, 0)                 # occupied stations a bit lighter
    for s in stations_in(period):
        pts = np.array(s["polygon"], np.int32)
        cv2.polylines(img, [pts], True, (235, 235, 235), 2)
        cx, cy = pts.mean(axis=0).astype(int)
        for color, width in [((40, 40, 40), 5), ((255, 255, 255), 2)]:      # white text with a dark edge
            cv2.putText(img, s["id"], (cx - 18, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, width)

    if with_labels:
        for p in load_people(frame, "labels").itertuples():
            cv2.rectangle(img, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), (255, 255, 255), 2)
    for p in people.itertuples():
        color = POSTURE_BGR.get(p.posture, (160, 160, 160))
        cv2.rectangle(img, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), color, 4)
        cv2.circle(img, (int((p.x1 + p.x2) / 2), int(p.y2)), 7, color, -1)     # foot point
    img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- page parts ----------

def kpi_tiles(f):
    k = summarise(f)
    cols = st.columns(4)
    cols[0].metric("People on the floor (mean)", f"{k['headcount']:.1f}", border=True,
                   help="Mean number of people the detector found per frame.")
    cols[1].metric("Most people in one frame", f"{k['headcount_max']:.0f}", border=True)
    cols[2].metric("Stations occupied", "–" if np.isnan(k["occupancy"]) else f"{k['occupancy']:.0%}", border=True,
                   help="Share of the stations of that layout with at least one person, mean over the frames.")
    cols[3].metric("People seated", f"{k['seated_share']:.0%}", border=True,
                   help="Seated people / all people found (posture model).")


def over_the_day(f, day, checkable):
    with_labels = checkable and st.checkbox(HAND_LABELS, key="labels_over_the_day")
    slots = per_10min(f).assign(series="pipeline")
    if with_labels:
        lab = load_frames(day, "labels")
        lab = lab[lab["frame"].isin(f["frame"])]
        slots = pd.concat([slots, per_10min(lab).assign(series="hand labels")])
    tip = [alt.Tooltip("series:N", title="Source"), alt.Tooltip("slot:T", title="From", format="%H:%M"),
           alt.Tooltip("headcount:Q", title="Mean people", format=".1f"),
           alt.Tooltip("headcount_max:Q", title="Most people"), alt.Tooltip("frames:Q", title="Frames")]
    st.markdown("**People on the floor** · mean per 10 minutes")
    st.altair_chart(time_chart(slots, "headcount", "People", "d", tip), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Stations occupied** · mean per 10 minutes")
        occ = slots[slots["series"] == "pipeline"].dropna(subset=["occupancy"])
        tip = [alt.Tooltip("slot:T", title="From", format="%H:%M"),
               alt.Tooltip("occupancy:Q", title="Stations occupied", format=".0%")]
        st.altair_chart(time_chart(occ, "occupancy", "Stations occupied", "%", tip), use_container_width=True)
    with right:
        st.markdown("**People seated** · per hour")
        st.altair_chart(seated_chart(f), use_container_width=True)


def stations_tab(f, day):
    sf = load_station_frames(day)
    sf = sf[sf["frame"].isin(f["frame"])].assign(occupied=lambda d: d["people"] > 0)
    if sf.empty:
        st.info("No stations in the frames picked (before the shift there are no stations).")
        return
    per_station = (sf.groupby("station").agg(occupied_share=("occupied", "mean"), people_mean=("people", "mean"),
                                             frames=("frame", "size")).reset_index())
    heat = (sf.groupby(["station", "hour"]).agg(occupied_share=("occupied", "mean"),
                                                people_mean=("people", "mean"), frames=("frame", "size"))
              .reset_index())
    heat["hour"] = heat["hour"].map(hour_label)
    layout = "old_layout" if (f["period"] == "old_layout").mean() > 0.5 else "new_layout"

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**How often someone was at each station** · all frames picked")
        st.image(station_map(per_station.set_index("station")["occupied_share"], layout), width="stretch")
    with right:
        st.markdown("**By hour**")
        st.altair_chart(heatmap(heat), use_container_width=True)

    states = load_station_states(day)
    bars = state_bars(states[states["frame"].isin(f["frame"])])
    st.markdown("**Station timeline** · empty, someone seated or someone standing, frame by frame")
    st.altair_chart(timeline(bars), use_container_width=True)
    st.caption("Standing = at least one person standing at the station in that frame; seated = people there, all "
               "seated. Nobody is followed from frame to frame: the frames are about 20 s apart and the system "
               "keeps no person IDs, so a bar says that someone was there, never who. Scroll to zoom in on the "
               "time, drag to move, double-click to reset; gaps mean no video.")
    with st.expander("Table"):
        st.dataframe(per_station, hide_index=True, column_config={
            "occupied_share": st.column_config.NumberColumn("Occupied", format="percent"),
            "people_mean": st.column_config.NumberColumn("Mean people", format="%.2f"),
            "frames": st.column_config.NumberColumn("Frames")})


def frames_tab(f, day, checkable):
    times = dict(zip(f["frame"], f["ts"].dt.strftime("%H:%M:%S")))
    options = list(times)
    frame = st.select_slider("Time of the frame", options, value=options[len(options) // 2], format_func=times.get)
    with_labels = checkable and st.checkbox(HAND_LABELS, key="labels_frames")
    row = f[f["frame"] == frame].iloc[0]

    left, right = st.columns([4, 1])
    with left:
        st.image(frame_image(frame, row["file"], row["period"], with_labels), width="stretch")
    with right:
        st.markdown(f"**Frame {frame}**  \n{row['ts']:%d %b %H:%M:%S}  \n{PERIODS[row['period']]}")
        st.metric("People found", int(row["headcount"]))
        st.markdown(f":blue[■] seated **{row['seated']}**  \n:orange[■] standing **{row['standing']}**")
        st.metric("Stations occupied", "–" if pd.isna(row["stations"])
                  else f"{int(row['occupied'])} of {int(row['stations'])}")
        if with_labels:
            labelled = load_frames(day, "labels").set_index("frame")["headcount"].get(frame)
            if labelled is not None:
                st.metric("Hand-labelled people", int(labelled), delta=int(row["headcount"] - labelled),
                          delta_color="off", help="Delta = pipeline minus hand labels.")
    st.caption("The frame is blurred so nobody can be recognised. Dot = foot point, which decides the station. "
               "Lighter stations have someone at them."
               + (" White boxes = hand labels." if with_labels else ""))


def all_days(days):
    rows, hourly = [], []
    for d in days.itertuples():
        f = load_frames(d.day)
        f = f[f["period"] != "pre_shift"]
        label = f"{pd.Timestamp(d.day):%a %d %b}"
        rows.append({"Day": label, "Used as": SPLITS[d.split],
                     "Layout": ", ".join(PERIODS[p] for p in f["period"].unique()),
                     "Time": f"{f['ts'].min():%H:%M}–{f['ts'].max():%H:%M}", **summarise(f)})
        h = f.groupby("hour").agg(headcount=("headcount", "mean"), frames=("frame", "size")).reset_index()
        hourly.append(h[h["frames"] >= 10].assign(day=label))     # skip an hour with only a frame or two
    table = pd.DataFrame(rows)
    hourly = pd.concat(hourly)
    hourly["session"] = np.where(hourly["hour"] < 12, "morning", "afternoon")

    st.markdown("**People on the floor** · mean per hour")
    st.altair_chart(
        alt.Chart(hourly)
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=50))
        .encode(x=alt.X("hour:Q", title="Hour", scale=alt.Scale(domain=[6, 17]), axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("headcount:Q", title="People"),
                color=alt.Color("day:N", title=None, sort=list(table["Day"]),
                                scale=alt.Scale(domain=list(table["Day"]), range=DAY_COLORS[:len(table)]),
                                legend=alt.Legend(orient="top")),
                detail="session:N",
                tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("hour:Q", title="Hour"),
                         alt.Tooltip("headcount:Q", title="Mean people", format=".1f")])
        .properties(height=280),
        use_container_width=True)
    st.markdown("**Whole days** · before-the-shift frames left out")
    st.dataframe(table, hide_index=True, column_config={
        "frames": st.column_config.NumberColumn("Frames"),
        "headcount": st.column_config.NumberColumn("Mean people", format="%.1f"),
        "headcount_max": st.column_config.NumberColumn("Most people"),
        "occupancy": st.column_config.NumberColumn("Stations occupied", format="percent"),
        "seated_share": st.column_config.NumberColumn("Seated", format="percent")})


def check_section(title, sentence, table=None, figure=None, figure_sentence=None):
    """one part of the Model check tab: a heading, one plain sentence, a figure and the table behind it"""
    st.markdown(f"#### {title}")
    st.markdown(sentence)
    if figure and (FIGURES / f"{figure}.png").exists():
        st.image(str(FIGURES / f"{figure}.png"), width=760)
        st.caption(figure_sentence)
    if table is not None:
        with st.expander("Table"):
            st.dataframe(table, hide_index=True)


def missing(name):
    st.caption(f"docs/results/{name}.csv not found: run src/validate.py (and src/train_posture.py) first.")


def model_check_tab():
    st.info("**How the numbers were checked.** The dataset comes with hand-drawn boxes around the people in "
            "the frames: the answer key. The models learned only from 17-19 Feb (training days). The hand "
            "labels of **20 Feb (test day)** and **21 Feb (validation day)** were **never used for training**: "
            "21 Feb only helped choose settings (when to stop training, 640 vs 960 pixels) and 20 Feb was kept "
            "aside for this final check. The numbers below are for the test day unless the table says otherwise.")

    h = load_result("validation_headcount")
    if h is None:
        missing("validation_headcount")
    else:
        t = h.set_index("split").loc["test"]
        check_section(
            "1. How many people are on the floor",
            f"On the test day the count is off by **{t['MAE per frame']:.2f} people per frame** on average "
            f"({t['within 2 people']:.0%} of frames within 2 people) and by **{t['MAE per 10 min']:.2f} people per "
            f"10 minutes**; guessing the training-day average would be off by "
            f"{t['baseline MAE (training-day mean)']:.2f}.",
            h, "validation_headcount",
            f"The pipeline (blue) follows the hand labels (orange) all day, slightly above them: it counts "
            f"{t['bias (model - labels)']:+.2f} people per frame on average.")

    o = load_result("validation_occupancy")
    if o is None:
        missing("validation_occupancy")
    else:
        t = o[o["split"] == "test"]
        pipe = t[t["method"].str.startswith("pipeline")].iloc[0]
        base = t[t["method"].str.startswith("baseline")].iloc[0]
        check_section(
            "2. Is a station occupied",
            f"For each station in each frame, the pipeline is right **{pipe['accuracy']:.0%}** of the time "
            f"(F1 **{pipe['F1']:.2f}**), against F1 {base['F1']:.2f} for always guessing each station's usual "
            f"state; the hourly share of time a station is occupied is off by "
            f"{100 * pipe['hourly occupancy MAE']:.0f} percentage points on average.", o)

    b = load_result("validation_by_station")
    if b is None:
        missing("validation_by_station")
    else:
        weak = b.nsmallest(3, "F1")
        far = weak[weak["person height (px)"] < 96]["station"].tolist()
        check_section(
            "3. Station by station",
            f"{(b['F1'] >= 0.9).sum()} of {len(b)} stations reach F1 0.9 or more; the weakest are "
            + ", ".join(f"{r.station} ({r.F1:.2f})" for r in weak.itertuples())
            + f", all occupied in under {weak['occupied (labels)'].max():.0%} of the frames"
            + (f", and {' and '.join(far)} are far from the camera (people under 96 px tall)." if far else "."),
            b, "validation_stations",
            "Each dot is one station: rarely used stations (left) and far ones (open circles) are hard, "
            "busy stations near the camera are almost always right.")

    c = load_result("validation_coverage")
    if c is None:
        missing("validation_coverage")
    else:
        low = c["foot y (px)"].str.split("-").str[0].astype(int)

        def at_station(rows):
            return (rows["people"] * rows["at_a_station"]).sum() / rows["people"].sum()
        check_section(
            "4. Which people the stations cover",
            f"In the new layout, **{at_station(c[low >= 450]):.0%}** of the hand-labelled people in the front "
            f"of the image (feet below 450 px) are inside a drawn station, but only "
            f"**{at_station(c[(low >= 250) & (low < 450)]):.0%}** between 250 and 450 px, so station numbers "
            f"describe the drawn stations, not every worker (the headcount still counts everyone).", c)

    p = load_result("posture_results")
    if p is None:
        missing("posture_results")
    else:
        final = p[p["method"].str.startswith("final")].iloc[0]
        rule = p[p["method"] == "box rule"].iloc[0]
        check_section(
            "5. Seated or standing",
            f"On the hand-labelled test-day crops the posture model is right **{final['test accuracy']:.0%}** of "
            f"the time (macro-F1 **{final['test macro-F1']:.2f}**, 95% CI {final['macro-F1 95% CI']}), against "
            f"macro-F1 {rule['test macro-F1']:.2f} for a simple rule on the shape of the box.",
            p, "posture_confusion",
            "Rows are the hand labels and columns what the model said: the diagonal holds the right answers, "
            "the other two boxes the mistakes.")

    s = load_result("validation_seated")
    if s is None:
        missing("validation_seated")
    else:
        hand = s[s["source"].str.startswith("hand")].iloc[0]
        allp = s[s["source"].str.contains("all detected")].iloc[0]
        tall = s[s["source"].str.contains("96 px")].iloc[0]
        lo, hi = (float(x) for x in str(hand["95% CI"]).split("-"))
        inside = lo <= allp["seated share"] <= hi and lo <= tall["seated share"] <= hi
        check_section(
            "6. Share of people seated",
            f"The pipeline says **{allp['seated share']:.0%}** of people sit on the test day "
            f"({tall['seated share']:.0%} for people 96 px or taller); the hand-labelled test crops say "
            f"**{hand['seated share']:.0%}** (95% CI {lo:.0%}-{hi:.0%}), so the pipeline is "
            f"{'inside' if inside else 'outside'} that range.", s)


def assistant_tab():
    try:
        from assistant.agent import ask      # added in the assistant step
    except ImportError as err:
        st.info(f"The assistant is not added yet ({err}).")
        return
    st.caption("Answers come from fixed database queries; a small local model picks the query and words the "
               "answer. It cannot see the camera frames.")
    history = st.session_state.setdefault("chat", [])     # kept while the browser tab stays open
    box = st.container()                                    # messages above the input box
    question = st.chat_input("e.g. What was the mean headcount on 20 Feb at 8:00?")
    with box:
        for msg in history:
            show_message(msg)
        if question:
            asked = {"role": "user", "text": question}
            show_message(asked)
            with st.spinner("Answering (a local model on the CPU can take up to a minute)..."):
                reply = ask(question)
            answer = {"role": "assistant", "text": reply["answer"], "method": reply["method"],
                      "seconds": reply["seconds"], "tools": reply["tools"]}
            show_message(answer)
            history += [asked, answer]


def show_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg["role"] == "assistant":
            st.caption(f"{msg['method']} · {msg['seconds']:.1f} s")
            if msg["tools"]:
                with st.expander("Database queries used"):
                    st.json(msg["tools"], expanded=False)


# ---------- the page ----------

if not DB.exists():
    st.error(f"No database at {DB}. Run the pipeline first: .venv/Scripts/python src/run_pipeline.py")
    st.stop()

days = load_days()
names = {d.day: f"{pd.Timestamp(d.day):%a %d %b} · {SPLITS[d.split]}" for d in days.itertuples()}
with st.sidebar:
    st.header("Filters")
    test_day = list(days["split"]).index("test") if "test" in set(days["split"]) else 0
    day = st.selectbox("Day", list(days["day"]), index=test_day, format_func=names.get)
    frames = load_frames(day)
    here = [p for p in PERIODS if p in set(frames["period"])]
    periods = st.multiselect("Layout periods", here, default=[p for p in here if p != "pre_shift"] or here,
                             format_func=PERIODS.get)
    first, last = int(frames["hour"].min()), int(frames["hour"].max()) + 1
    hours = st.slider("Hours", first, last, (first, last), format="%d:00") if last - first > 1 else (first, last)
    st.divider()
    st.caption("Camera frames are blurred. The system counts people and their posture only: it does not "
               "identify anyone or measure how much anyone produces.")

# hand labels are shown only on days that were never used for training (test 20 Feb, validation 21 Feb)
checkable = days.set_index("day").loc[day, "split"] in ("val", "test")
f = frames[frames["period"].isin(periods) & frames["hour"].between(hours[0], hours[1] - 1)]
st.title("Sewing floor: presence and station use")
if f.empty:
    st.warning("No frames for these filters.")
    st.stop()
st.caption(f"{names[day]} · {f['ts'].min():%H:%M}–{f['ts'].max():%H:%M} · {len(f)} frames (one every ~20 s) "
           "· numbers from the detector and posture model")
kpi_tiles(f)

tabs = st.tabs(["Over the day", "Stations", "Frames", "All days", "Model check", "Ask the data"])
with tabs[0]:
    over_the_day(f, day, checkable)
with tabs[1]:
    stations_tab(f, day)
with tabs[2]:
    frames_tab(f, day, checkable)
with tabs[3]:
    all_days(days)
with tabs[4]:
    model_check_tab()
with tabs[5]:
    assistant_tab()