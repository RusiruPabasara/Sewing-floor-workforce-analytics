"""Station polygons: which stations exist in each layout period, and which station a person is at.

configs/stations.json holds two parts:
  shared    stations drawn on the new-layout frame (S01, S02, ...)
  old_only  stations redrawn on the old-layout frame where tables were in another place (O01, ...)
An old_only station replaces every shared station it overlaps, so:
  new layout  = all shared stations
  old layout  = old_only stations + the shared stations that were not replaced
  changeover  = only the shared stations that were not replaced (the same in both layouts),
                because the changed part of the floor was being rebuilt
A person is at a station when their foot point (bottom-centre of the person box) is inside it.

Run this file to check the drawn stations against the labelled people and save an overview figure:
    .venv/Scripts/python src/stations.py
"""
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Polygon as PolygonPatch
from matplotlib.path import Path as Polygon

STATIONS = Path("configs/stations.json")
PERIODS = Path("configs/periods.json")
MIN_OVERLAP = 0.2   # an old_only station replaces a shared station covering 20%+ of its area
KIND_NAMES = {"both": "same in both layouts", "new": "new layout only", "old": "old layout only"}
KIND_COLORS = {"both": "#257de0", "new": "#00b894", "old": "#f47230"}


def load_stations(path=STATIONS):
    return json.loads(Path(path).read_text())


def load_periods(path=PERIODS):
    return json.loads(Path(path).read_text())


def period_of(frame, periods):
    """layout period of a frame number, from configs/periods.json"""
    for name, (first, last) in periods.items():
        if first <= frame <= last:
            return name
    return None


def polygon_mask(polygon, shape=(1080, 1920)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(polygon, np.int32)], 1)
    return m.astype(bool)


def replaced_in_old(stations):
    """ids of shared stations that an old_only station overlaps (their tables were elsewhere)"""
    olds = [polygon_mask(s["polygon"]) for s in stations if s["part"] == "old_only"]
    if not olds:
        return set()
    old_area = np.logical_or.reduce(olds)
    out = set()
    for s in stations:
        if s["part"] == "shared":
            m = polygon_mask(s["polygon"])
            if (m & old_area).sum() >= MIN_OVERLAP * m.sum():
                out.add(s["id"])
    return out


def stations_by_period(stations):
    """the stations that exist in each period (work this out once, then reuse it)"""
    replaced = replaced_in_old(stations)
    shared = [s for s in stations if s["part"] == "shared"]
    unchanged = [s for s in shared if s["id"] not in replaced]
    return {"old_layout": [s for s in stations if s["part"] == "old_only"] + unchanged,
            "changeover": unchanged,
            "new_layout": shared,
            "pre_shift": []}


def kind_of(station, replaced):
    """'both', 'new' or 'old': in which layouts this station exists"""
    if station["part"] == "old_only":
        return "old"
    return "new" if station["id"] in replaced else "both"


def assign(foot_xy, stations):
    """station id for each foot point (x, y), or None when the point is not inside any station"""
    foot_xy = np.asarray(foot_xy, float).reshape(-1, 2)
    out = np.full(len(foot_xy), None, dtype=object)
    free = np.ones(len(foot_xy), bool)
    for s in stations:
        inside = free & Polygon(s["polygon"]).contains_points(foot_xy)
        out[inside] = s["id"]
        free &= ~inside
    return out


def main():
    stations = load_stations()
    by_period = stations_by_period(stations)
    replaced = replaced_in_old(stations)
    boxes = pd.read_csv("data/processed/boxes.csv")
    people = boxes[(boxes["name"] == "person") & (boxes["kept"].astype(str) == "True")
                   & boxes["period"].isin(["old_layout", "changeover", "new_layout"])].copy()

    # which station each labelled person is at, using the stations of their period
    people["station"] = None
    for period, grp in people.groupby("period"):
        people.loc[grp.index, "station"] = assign(grp[["foot_x", "foot_y"]], by_period[period])

    print("Stations per period:", {p: len(s) for p, s in by_period.items() if p != "pre_shift"})
    print("Shared stations replaced in the old layout:", ", ".join(sorted(replaced)) or "none")
    print("\nShare of labelled people sitting or standing at a station:")
    print(people.groupby("period")["station"].apply(lambda s: s.notna().mean()).round(3).to_string())

    # per station: how often is it occupied, and how often by 2+ people (= maybe drawn too big)
    rows = []
    for s in stations:
        periods = [p for p, lst in by_period.items() if s in lst]
        frames = people[people["period"].isin(periods)]
        n_frames = frames["frame"].nunique()
        at = frames[frames["station"] == s["id"]].groupby("frame").size()
        rows.append({"station": s["id"], "layouts": KIND_NAMES[kind_of(s, replaced)], "frames": n_frames,
                     "occupied": round(len(at) / n_frames, 3),
                     "two_or_more": round((at >= 2).sum() / n_frames, 3)})
    check = pd.DataFrame(rows)
    Path("docs/results").mkdir(parents=True, exist_ok=True)
    check.to_csv("docs/results/station_check.csv", index=False)
    print("\nPer station (share of frames with people):")
    print(check.to_string(index=False))
    rare, crowded = check[check["occupied"] < 0.05], check[check["two_or_more"] > 0.10]
    if len(rare):
        print("\nCheck these stations, almost never occupied:", ", ".join(rare["station"]))
    if len(crowded):
        print("Check these stations, often 2+ people (maybe drawn too big):", ", ".join(crowded["station"]))

    # overview figure on blurred frames (no faces can be recognised)
    images = Path("data/raw/train/images")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4))
    for ax, (title, frame, period) in zip(axes, [("Old layout (17 Feb)", 300, "old_layout"),
                                                ("New layout (from 18 Feb)", 2000, "new_layout")]):
        img = cv2.imread(str(next(images.glob(f"frame_{frame}_jpg*.jpg"))))
        img = cv2.GaussianBlur(img, (0, 0), 12)
        img = (0.55 * img + 0.45 * 255).astype(np.uint8)       # lighter, so the stations stand out
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for s in by_period[period]:
            color = KIND_COLORS[kind_of(s, replaced)]
            ax.add_patch(PolygonPatch(s["polygon"], closed=True, fill=True, alpha=0.35,
                                      facecolor=color, edgecolor=color, lw=1.5))
            cx, cy = np.mean(s["polygon"], axis=0)
            ax.text(cx, cy, s["id"], ha="center", va="center", fontsize=7, color="black")
        ax.set_title(title, loc="left", fontsize=11)
        ax.axis("off")
    fig.legend(handles=[Patch(color=c, alpha=0.6, label=KIND_NAMES[k]) for k, c in KIND_COLORS.items()],
               loc="lower center", ncol=3, frameon=False)
    plt.tight_layout(rect=(0, 0.07, 1, 0.97))
    Path("docs/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig("docs/figures/stations.png", dpi=150)
    print("\nSaved docs/results/station_check.csv and docs/figures/stations.png")


if __name__ == "__main__":
    main()