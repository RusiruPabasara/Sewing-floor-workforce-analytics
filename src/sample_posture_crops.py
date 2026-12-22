"""Pick random labelled person boxes for posture labelling and save a padded crop of each.

Train crops come from the training days (17-19 Feb) and test crops from the test day (20 Feb),
so the posture classifier is tested on a day it never saw. Crops are cut from the labelled
boxes, not from detections, so posture is judged separately from the detector.

Run from the repo root:
    .venv/Scripts/python src/sample_posture_crops.py
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd

BOXES = Path("data/processed/boxes.csv")
IMAGES = Path("data/raw/train/images")
CROPS = Path("data/processed/posture_crops")
OUT = Path("annotations/posture_crops.csv")
PAD = 0.25   # space added on each side, as a share of the box size
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=120)
    args = ap.parse_args()

    boxes = pd.read_csv(BOXES)
    people = boxes[(boxes["name"] == "person") & (boxes["kept"].astype(str) == "True")]
    picks = pd.concat([
        people[people["split"] == "train"].sample(args.n_train, random_state=SEED),
        people[people["split"] == "test"].sample(args.n_test, random_state=SEED),
    ])
    # mix the days, so the labelling order gives no hint which split a crop is from
    picks = picks.sample(frac=1, random_state=SEED).reset_index(drop=True)

    CROPS.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, p in picks.iterrows():
        img = cv2.imread(str(IMAGES / p["file"]))
        H, W = img.shape[:2]
        x1, y1 = p["xc"] - p["w"] / 2, p["yc"] - p["h"] / 2
        x2, y2 = p["xc"] + p["w"] / 2, p["yc"] + p["h"] / 2
        cx1, cy1 = int(max(0, x1 - PAD * p["w"])), int(max(0, y1 - PAD * p["h"]))
        cx2, cy2 = int(min(W, x2 + PAD * p["w"])), int(min(H, y2 + PAD * p["h"]))
        crop_id = f"c{i:04d}"
        cv2.imwrite(str(CROPS / f"{crop_id}.jpg"), img[cy1:cy2, cx1:cx2])
        rows.append({"crop_id": crop_id, "file": p["file"], "frame": p["frame"], "day": p["day"],
                     "split": p["split"], "period": p["period"],
                     "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                     "box_h": round(p["h"], 1), "crop_x1": cx1, "crop_y1": cy1})

    crops = pd.DataFrame(rows)
    crops.to_csv(OUT, index=False)
    print(f"Saved {len(crops)} crops to {CROPS}")
    print(crops.groupby(["split", "day"]).size().to_string())
    print("Box height (px): median", crops["box_h"].median(), "| under 64 px:", (crops["box_h"] < 64).sum())


if __name__ == "__main__":
    main()