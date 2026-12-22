"""Label posture crops with one key press each.

Keys: s = seated, t = standing, u = unclear, b = back one crop, q = save and quit.
Each answer is saved straight away, so you can stop any time and carry on later.

Run from the repo root:
    .venv/Scripts/python src/label_posture.py             first pass, all crops
    .venv/Scripts/python src/label_posture.py --relabel   a random 10% again, first labels hidden
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CROPS_CSV = Path("annotations/posture_crops.csv")
CROPS = Path("data/processed/posture_crops")
FIRST = Path("annotations/posture_labels.csv")
SECOND = Path("annotations/posture_relabels.csv")
KEYS = {ord("s"): "seated", ord("t"): "standing", ord("u"): "unclear"}
SHOW_H = 420   # crops are enlarged to this height on screen


def read_labels(path):
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["crop_id"], df["label"]))


def save_labels(labels, path):
    pd.DataFrame({"crop_id": list(labels), "label": list(labels.values())}).to_csv(path, index=False)


def screen(img, box, text):
    """enlarge the crop, draw the person's box in green, and put a help line on top"""
    scale = SHOW_H / img.shape[0]
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    x1, y1, x2, y2 = (int(v * scale) for v in box)
    cv2.rectangle(big, (x1, y1), (x2, y2), (0, 255, 0), 2)
    canvas = np.full((SHOW_H + 40, max(big.shape[1], 780), 3), 255, np.uint8)
    canvas[40:, :big.shape[1]] = big
    cv2.putText(canvas, text, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relabel", action="store_true")
    args = ap.parse_args()

    crops = pd.read_csv(CROPS_CSV).set_index("crop_id")
    if args.relabel:
        queue = pd.read_csv(FIRST)["crop_id"].sample(frac=0.10, random_state=7).tolist()
        out = SECOND
    else:
        queue = crops.index.tolist()
        out = FIRST
    labels = read_labels(out)
    i = next((k for k, c in enumerate(queue) if c not in labels), len(queue))  # continue where I stopped

    while i < len(queue):
        cid = queue[i]
        r = crops.loc[cid]
        img = cv2.imread(str(CROPS / f"{cid}.jpg"))
        box = (r.x1 - r.crop_x1, r.y1 - r.crop_y1, r.x2 - r.crop_x1, r.y2 - r.crop_y1)
        text = f"{i + 1}/{len(queue)}  [{labels.get(cid, '-')}]   s=seated  t=standing  u=unclear  b=back  q=quit"
        cv2.imshow("posture", screen(img, box, text))
        key = cv2.waitKey(0) & 0xFF
        if key in KEYS:
            labels[cid] = KEYS[key]
            save_labels(labels, out)
            i += 1
        elif key == ord("b") and i > 0:
            i -= 1
        elif key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()
    print(f"{len(labels)}/{len(queue)} labelled -> {out}")
    print(pd.Series(labels).value_counts().to_string())


if __name__ == "__main__":
    main()