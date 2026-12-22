"""Draw station polygons by clicking on a reference frame. Saves to configs/stations.json.

Parts (see src/stations.py):
  shared    drawn on the new-layout frame
  old_only  drawn on the old-layout frame, only where the tables were in another place;
            it replaces every shared station it overlaps (in the old layout only)
Pink dots = foot points of labelled people on the training days. Draw each station around
one cluster of dots (where one worker sits or stands), not around the table top.

Colours: blue = same in both layouts, green = new layout only, orange = old layout only.

Mouse and keys (click on the picture window first):
  left click = add a corner     Enter or right click = finish the station (3+ corners)
  z = undo (a corner, or else the last station of this part)
  x = delete the station of this part under the mouse pointer
  t = switch to the other layout's frame       d = show / hide the dots       q = save and quit
Every change is saved straight away, so you can stop and carry on later.

Run from the repo root:
    .venv/Scripts/python src/draw_stations.py --part shared
    .venv/Scripts/python src/draw_stations.py --part old_only
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from stations import kind_of, replaced_in_old, stations_by_period

STATIONS = Path("configs/stations.json")
BOXES = Path("data/processed/boxes.csv")
IMAGES = Path("data/raw/train/images")
REF_FRAME = {"old": 300, "new": 2000}            # one busy frame from each layout
PERIOD = {"old": "old_layout", "new": "new_layout"}
PARTS = {"shared": ("new", "S"), "old_only": ("old", "O")}                    # frame, id letter
COLOR = {"both": (224, 125, 37), "new": (148, 184, 0), "old": (48, 114, 244)}  # BGR
BAR_H = 30


def save_stations(stations):
    STATIONS.parent.mkdir(parents=True, exist_ok=True)
    STATIONS.write_text("[\n" + ",\n".join(json.dumps(s) for s in stations) + "\n]\n")


def backgrounds(boxes):
    """for each layout: the reference frame, plain and with the foot-point dots"""
    out = {}
    for layout, frame in REF_FRAME.items():
        img = cv2.imread(str(next(IMAGES.glob(f"frame_{frame}_jpg*.jpg"))))
        feet = boxes.loc[boxes["period"] == PERIOD[layout], ["foot_x", "foot_y"]]
        feet = feet.sample(min(len(feet), 5000), random_state=0)   # a sample, so the frame stays visible
        dots = img.copy()
        for x, y in feet.to_numpy().astype(int):
            cv2.circle(dots, (int(x), int(y)), 3, (255, 0, 255), -1)
        out[layout] = (img, cv2.addWeighted(dots, 0.6, img, 0.4, 0))
    return out


def draw(bg, stations, part, layout, corners, scale):
    """the picture shown in the window: frame, stations of this layout, the station being drawn, help bar"""
    img = bg.copy()
    replaced = replaced_in_old(stations)
    for s in stations_by_period(stations)[PERIOD[layout]]:
        pts = np.array(s["polygon"], np.int32)
        cv2.polylines(img, [pts], True, COLOR[kind_of(s, replaced)], 5 if s["part"] == part else 2, cv2.LINE_AA)
        cx, cy = pts.mean(axis=0).astype(int)
        for color, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(img, s["id"], (cx - 22, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thick, cv2.LINE_AA)
    if corners:
        pts = np.array(corners, np.int32)
        cv2.polylines(img, [pts], False, (0, 0, 255), 3, cv2.LINE_AA)
        for p in corners:
            cv2.circle(img, tuple(p), 7, (0, 0, 255), -1)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    n = sum(s["part"] == part for s in stations)
    text = (f"{part}: {n} | frame: {layout} | click=corner Enter=finish z=undo x=delete "
            f"t=other frame d=dots q=quit")
    bar = np.full((BAR_H, small.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([small, bar])   # help bar at the bottom, so clicks on the picture need no shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=list(PARTS))
    ap.add_argument("--scale", type=float, default=0.6, help="window size as a share of the full frame")
    args = ap.parse_args()
    prefix = PARTS[args.part][1]

    boxes = pd.read_csv(BOXES)
    boxes = boxes[(boxes["name"] == "person") & (boxes["kept"].astype(str) == "True") & (boxes["split"] == "train")]
    bgs = backgrounds(boxes)
    stations = json.loads(STATIONS.read_text()) if STATIONS.exists() else []
    st = {"layout": PARTS[args.part][0], "corners": [], "dots": True, "changed": True, "mouse": (0, 0)}

    def finish():
        if len(st["corners"]) < 3:
            return
        nums = [int(s["id"][1:]) for s in stations if s["part"] == args.part]
        stations.append({"id": f"{prefix}{(max(nums) + 1) if nums else 1:02d}", "part": args.part,
                         "polygon": st["corners"]})
        st["corners"] = []
        save_stations(stations)

    def delete_under_mouse():
        for i, s in enumerate(stations):
            poly = np.array(s["polygon"], np.float32)
            if s["part"] == args.part and cv2.pointPolygonTest(poly, st["mouse"], False) >= 0:
                print("deleted", stations.pop(i)["id"])
                save_stations(stations)
                return

    def on_mouse(event, x, y, flags, param):
        full = (int(round(x / args.scale)), int(round(y / args.scale)))
        if event == cv2.EVENT_MOUSEMOVE:
            st["mouse"] = full
            return
        if event == cv2.EVENT_LBUTTONDOWN and y < int(1080 * args.scale):
            st["corners"].append(list(full))
        elif event == cv2.EVENT_RBUTTONDOWN:
            finish()
        else:
            return
        st["changed"] = True

    cv2.namedWindow("stations", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("stations", on_mouse)
    while True:
        if st["changed"]:
            bg = bgs[st["layout"]][1 if st["dots"] else 0]
            cv2.imshow("stations", draw(bg, stations, args.part, st["layout"], st["corners"], args.scale))
            st["changed"] = False
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            if cv2.getWindowProperty("stations", cv2.WND_PROP_VISIBLE) < 1:   # window closed with X
                break
            continue
        if key in (13, 10):
            finish()
        elif key == ord("z"):
            if st["corners"]:
                st["corners"].pop()
            else:
                mine = [i for i, s in enumerate(stations) if s["part"] == args.part]
                if mine:
                    stations.pop(mine[-1])
                    save_stations(stations)
        elif key == ord("x"):
            delete_under_mouse()
        elif key == ord("t"):
            st["layout"] = "old" if st["layout"] == "new" else "new"
        elif key == ord("d"):
            st["dots"] = not st["dots"]
        elif key in (ord("q"), 27):
            break
        st["changed"] = True
    cv2.destroyAllWindows()
    save_stations(stations)
    print(f"Saved {STATIONS}:", pd.Series([s["part"] for s in stations]).value_counts().to_dict())


if __name__ == "__main__":
    main()