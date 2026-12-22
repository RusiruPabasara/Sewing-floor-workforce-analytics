"""Check the pipeline's numbers against the hand-labelled people (source 'labels' in floor.db).

The validation day (21 Feb) and the test day (20 Feb) count; the training days are shown for comparison only.
  1. headcount: error per frame (MAE, bias, frames within 1 and 2 people) and per 10 minutes
  2. station occupancy: is each station occupied in each frame (accuracy, precision, recall, F1),
     and the hourly share of time each station was occupied (MAE).
     Baseline without any model: each station's usual state on the training days (from the labels).
  3. every station on the test day, to see which stations are hard and why
  4. seated share on the test day: pipeline vs the hand-labelled test crops (unclear left out)

Run after src/run_pipeline.py:
    .venv/Scripts/python src/validate.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from db import query

RESULTS, FIGURES = Path("docs/results"), Path("docs/figures")
SPLITS = ["val", "test", "train"]
FAR_PX = 96          # stations where the labelled people are on average shorter than this = far stations
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#e6e6e6"
METHODS = {"model": "pipeline (detector + stations)", "baseline": "baseline: station's usual state"}


def scores(truth, pred):
    return {"accuracy": accuracy_score(truth, pred), "precision": precision_score(truth, pred, zero_division=0),
            "recall": recall_score(truth, pred, zero_division=0), "F1": f1_score(truth, pred, zero_division=0)}


def wilson(k, n, z=1.96):
    """95% confidence interval of a share k / n"""
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def headcount():
    f = query("""SELECT m.split, m.frame, m.ts, m.headcount AS model, l.headcount AS labels
                 FROM frames m JOIN frames l ON l.source = 'labels' AND l.frame = m.frame
                 WHERE m.source = 'model'""")
    f["err"] = f["model"] - f["labels"]
    f["slot"] = pd.to_datetime(f["ts"]).dt.floor("10min")
    slots = f.groupby(["split", "slot"])[["model", "labels"]].mean().reset_index()
    train_mean = f.loc[f["split"] == "train", "labels"].mean()
    rows = []
    for split in SPLITS:
        g, s = f[f["split"] == split], slots[slots["split"] == split]
        rows.append({"split": split, "frames": len(g), "labelled mean": g["labels"].mean(),
                     "model mean": g["model"].mean(), "MAE per frame": g["err"].abs().mean(),
                     "bias (model - labels)": g["err"].mean(), "within 1 person": (g["err"].abs() <= 1).mean(),
                     "within 2 people": (g["err"].abs() <= 2).mean(),
                     "MAE per 10 min": (s["model"] - s["labels"]).abs().mean(),
                     "baseline MAE (training-day mean)": (g["labels"] - train_mean).abs().mean()})
    return pd.DataFrame(rows).round(3), slots


def occupancy():
    o = query("""SELECT f.split, f.day, f.hour, m.frame, m.station, m.people > 0 AS model, l.people > 0 AS labels
                 FROM station_occupancy m
                 JOIN station_occupancy l ON l.source = 'labels' AND l.frame = m.frame AND l.station = m.station
                 JOIN frames f ON f.source = 'model' AND f.frame = m.frame
                 WHERE m.source = 'model'""")
    o[["model", "labels"]] = o[["model", "labels"]].astype(bool)
    usual = o[o["split"] == "train"].groupby("station")["labels"].mean()   # share of training frames occupied
    o["baseline"] = o["station"].map(usual) >= 0.5
    hourly = o.groupby(["split", "day", "hour", "station"])[["model", "labels"]].mean().reset_index()
    hourly["baseline"] = hourly["station"].map(usual)

    rows = []
    for split in SPLITS:
        g, h = o[o["split"] == split], hourly[hourly["split"] == split]
        for method, name in METHODS.items():
            rows.append({"split": split, "method": name, "station-frames": len(g), **scores(g["labels"], g[method]),
                         "hourly occupancy MAE": (h[method] - h["labels"]).abs().mean()})

    # every station on the test day
    height = query("""SELECT station, AVG(height) AS h FROM detections
                      WHERE source = 'labels' AND station IS NOT NULL GROUP BY station""").set_index("station")["h"]
    layouts = query("SELECT station, layouts FROM stations").set_index("station")["layouts"]
    per = []
    for st, g in o[o["split"] == "test"].groupby("station"):
        per.append({"station": st, "layouts": layouts[st], "person height (px)": height[st],
                    "occupied (labels)": g["labels"].mean(), "occupied (model)": g["model"].mean(),
                    **scores(g["labels"], g["model"])})
    per = pd.DataFrame(per).sort_values("F1").round(3)
    return pd.DataFrame(rows).round(3), per


def seated():
    crops = pd.read_csv("annotations/posture_crops.csv").merge(pd.read_csv("annotations/posture_labels.csv"),
                                                               on="crop_id")
    hand = crops[(crops["split"] == "test") & (crops["label"] != "unclear")]
    k, n = int((hand["label"] == "seated").sum()), len(hand)
    lo, hi = wilson(k, n)
    rows = [{"source": "hand labels, random test crops (unclear left out)", "people": n,
             "seated share": k / n, "95% CI": f"{lo:.2f}-{hi:.2f}"}]
    for name, extra in [("pipeline, all detected people", ""),
                        (f"pipeline, people {FAR_PX} px or taller", f"AND d.height >= {FAR_PX}")]:
        m = query(f"""SELECT d.posture, COUNT(*) AS n FROM detections d
                      JOIN frames f ON f.source = 'model' AND f.frame = d.frame
                      WHERE d.source = 'model' AND f.split = 'test' {extra} GROUP BY d.posture""")
        m = m.set_index("posture")["n"]
        rows.append({"source": name, "people": int(m.sum()), "seated share": m.get("seated", 0) / m.sum(),
                     "95% CI": ""})
    return pd.DataFrame(rows).round(3)

def coverage():
    d = query("""SELECT d.foot_y, d.height, d.station FROM detections d
                 JOIN frames f ON f.source = d.source AND f.frame = d.frame
                 WHERE d.source = 'labels' AND f.period = 'new_layout'""")
    bands = [0, 250, 350, 450, 600, 800, 1080]
    d["foot y (px)"] = pd.cut(d["foot_y"].clip(0, 1080), bands, include_lowest=True,
                              labels=[f"{a}-{b}" for a, b in zip(bands, bands[1:])])
    out = d.groupby("foot y (px)", observed=True).agg(people=("height", "size"), person_height=("height", "median"),
                                                      at_a_station=("station", lambda s: s.notna().mean()))
    out.insert(1, "share of people", out["people"] / out["people"].sum())
    return out.reset_index().round(3)

def plot_headcount(slots):
    t = slots[slots["split"] == "test"].set_index("slot")
    t = t.reindex(pd.date_range(t.index.min(), t.index.max(), freq="10min"))   # gaps show as breaks
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(t.index, t["labels"], color=ORANGE, lw=2, label="hand labels")
    ax.plot(t.index, t["model"], color=BLUE, lw=2, label="pipeline (model)")
    ax.set_title("Test day (20 Feb): people on the floor, mean per 10 minutes", loc="left", fontsize=11)
    ax.set_ylabel("people per frame")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_ylim(bottom=0)
    gaps = t.index[t["labels"].isna()]
    if len(gaps):   # write a note in the time without frames
        ax.text(gaps[len(gaps) // 2], 12.5, "no frames in the dataset", ha="center", fontsize=9, color="#888888")
    ax.grid(axis="y", color=GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "validation_headcount.png", dpi=150)
    plt.close(fig)


def plot_stations(per):
    far = per["person height (px)"] < FAR_PX
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(per.loc[~far, "occupied (labels)"], per.loc[~far, "F1"], s=60, color=BLUE,
               edgecolor="white", lw=1.5, label="near station", zorder=3)
    ax.scatter(per.loc[far, "occupied (labels)"], per.loc[far, "F1"], s=60, facecolor="white",
               edgecolor=BLUE, lw=2, label=f"far station (people under {FAR_PX} px tall)", zorder=3)
    for _, r in per[per["F1"] < 0.9].iterrows():   # name only the weaker stations (far ones on the left)
        left = r["person height (px)"] < FAR_PX
        ax.annotate(r["station"], (r["occupied (labels)"], r["F1"]), xytext=(-8 if left else 6, -3),
                    textcoords="offset points", ha="right" if left else "left", fontsize=8, color=INK)
    ax.set_xlabel("share of test-day frames the station is occupied (hand labels)")
    ax.set_ylabel("F1, occupied or not, per frame")
    ax.set_title("Test day: station occupancy, pipeline vs hand labels", loc="left", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "validation_stations.png", dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    count, slots = headcount()
    occ, per = occupancy()
    seat = seated()
    cover = coverage()
    count.to_csv(RESULTS / "validation_headcount.csv", index=False)
    occ.to_csv(RESULTS / "validation_occupancy.csv", index=False)
    per.to_csv(RESULTS / "validation_by_station.csv", index=False)
    seat.to_csv(RESULTS / "validation_seated.csv", index=False)
    cover.to_csv(RESULTS / "validation_coverage.csv", index=False)
    plot_headcount(slots)
    plot_stations(per)

    print("1. Headcount, pipeline vs hand labels:\n" + count.to_string(index=False))
    print("\n2. Station occupancy:\n" + occ.to_string(index=False))
    print("\n3. Test day, every station (weakest first):\n" + per.to_string(index=False))
    print("\n4. Seated share on the test day:\n" + seat.to_string(index=False))
    print("\n5. New layout, hand-labelled people from the back (top of frame) to the front:\n"
          + cover.to_string(index=False))
    print("\nSaved 5 tables in docs/results and 2 figures in docs/figures")


if __name__ == "__main__":
    main()