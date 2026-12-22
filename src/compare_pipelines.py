"""Ablation: the whole pipeline with the 640 detector (the main system) against the 960 detector.

Both databases hold the same hand-labelled people, so the model numbers can be compared on the
validation and test days. The pipeline keeps people found at confidence 0.25 or more, so a higher
threshold can be tried afterwards without running the detector again: 0.25 to 0.50 for both.
Each detector's threshold is chosen on the validation day (lowest headcount MAE); the test day
is then reported once, at that threshold.

Run after both pipelines:
    .venv/Scripts/python src/run_pipeline.py --config configs/pipeline_960.yaml
    .venv/Scripts/python src/compare_pipelines.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score

from db import query

PIPELINES = {"640 (main)": "data/processed/floor.db", "960": "data/processed/floor_960.db"}
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
SPLITS = ["val", "test"]
FAR_PX = 96            # far station = the labelled people there are on average shorter than this
STYLE = {"640 (main)": dict(color="#257de0", marker="o"), "960": dict(color="#333333", marker="s")}
RESULTS, FIGURES = Path("docs/results"), Path("docs/figures")


def evaluate(path, far):
    """headcount and station numbers of one pipeline, for every threshold and day"""
    days = "frame IN (SELECT frame FROM frames WHERE source = 'labels' AND split IN ('val', 'test'))"
    frames = query("SELECT frame, split, headcount FROM frames WHERE source = 'labels' AND split IN ('val', 'test')",
                   path=path)
    people = query(f"SELECT frame, conf, station FROM detections WHERE source = 'model' AND {days}", path=path)
    occ = query(f"SELECT frame, station, people > 0 AS labels FROM station_occupancy "
                f"WHERE source = 'labels' AND {days}", path=path).merge(frames[["frame", "split"]], on="frame")
    occ["labels"] = occ["labels"].astype(bool)
    rows = []
    for t in THRESHOLDS:
        kept = people[people["conf"] >= t]
        count = frames.merge(kept.groupby("frame").size().rename("model"), on="frame", how="left")
        count["err"] = count["model"].fillna(0) - count["headcount"]
        at = kept.dropna(subset=["station"]).groupby(["frame", "station"]).size().rename("n").reset_index()
        o = occ.merge(at, on=["frame", "station"], how="left")
        o["model"] = o["n"].notna()
        for split in SPLITS:
            c, s = count[count["split"] == split], o[o["split"] == split]
            f = s[s["station"].isin(far)]
            rows.append({"split": split, "conf": t, "headcount MAE": c["err"].abs().mean(),
                         "headcount bias": c["err"].mean(), "station F1": f1_score(s["labels"], s["model"]),
                         "far-station F1": f1_score(f["labels"], f["model"])})
    return pd.DataFrame(rows)


def plot(res):
    val = res[res["split"] == "val"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col in zip(axes, ["headcount MAE", "station F1"]):
        for name, g in val.groupby("detector", sort=False):
            ax.plot(g["conf"], g[col], lw=2, ms=6, label=f"{name} detector", **STYLE[name])
        ax.set_title(f"{col} (validation day)", loc="left", fontsize=11)
        ax.set_xlabel("confidence threshold")
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("people per frame")
    axes[1].set_ylabel("F1 (axis starts at 0.80)")
    axes[1].set_ylim(0.8, 0.88)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "pipeline_640_vs_960.png", dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    far = query(f"""SELECT station FROM detections WHERE source = 'labels' AND station IS NOT NULL
                    GROUP BY station HAVING AVG(height) < {FAR_PX}""", path=PIPELINES["640 (main)"])["station"]
    res = pd.concat([evaluate(path, list(far)).assign(detector=name) for name, path in PIPELINES.items()])
    res = res[["detector", "split", "conf", "headcount MAE", "headcount bias", "station F1",
               "far-station F1"]].round(3)
    res.to_csv(RESULTS / "pipeline_640_vs_960.csv", index=False)

    # each detector's threshold is chosen on the validation day, then the test day is read once
    summary = []
    for name, g in res.groupby("detector", sort=False):
        conf = g[g["split"] == "val"].sort_values(["headcount MAE", "station F1"], ascending=[True, False])["conf"].iloc[0]
        v, t = (g[(g["split"] == s) & (g["conf"] == conf)].iloc[0] for s in SPLITS)
        summary.append({"detector": name, "conf (chosen on val)": conf, "val headcount MAE": v["headcount MAE"],
                        "val station F1": v["station F1"], "val far-station F1": v["far-station F1"],
                        "test headcount MAE": t["headcount MAE"], "test headcount bias": t["headcount bias"],
                        "test station F1": t["station F1"], "test far-station F1": t["far-station F1"]})
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "pipeline_640_vs_960_summary.csv", index=False)
    plot(res)

    print("Far stations (labelled people under", FAR_PX, "px):", ", ".join(far))
    print("\nValidation day, every threshold:\n" + res[res["split"] == "val"].to_string(index=False))
    print("\nEach detector at its threshold chosen on the validation day:\n" + summary.to_string(index=False))
    print("\nSaved 2 tables in docs/results and docs/figures/pipeline_640_vs_960.png")


if __name__ == "__main__":
    main()