"""One command that turns the CCTV frames into the SQLite database used by the dashboard and the assistant.

For every kept frame (repeats removed) it:
  1. finds the people with the fine-tuned detector
  2. decides seated or standing for each person (pose + random forest; box rule when the pose fails)
  3. puts each person at a station when their foot point is inside a station of that layout period
  4. saves the frame, its people and its station occupancy to SQLite (src/db.py)
The hand-labelled boxes go through step 3 and 4 too, as source 'labels', so the model can later be
checked against the labels with one query. At the end the 10-minute and hourly tables are built.

Run from the repo root:
    .venv/Scripts/python src/run_pipeline.py --config configs/pipeline.yaml --limit 50   (quick test)
    .venv/Scripts/python src/run_pipeline.py --config configs/pipeline.yaml              (all frames)
It can be stopped with Ctrl+C and started again: frames already in the database are skipped.
To start again from nothing, delete data/processed/floor.db.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from db import connect
from metrics import build_metrics
from posture import crop_person, find_pose, pose_features, predict_posture
from stations import KIND_NAMES, assign, kind_of, load_stations, replaced_in_old, stations_by_period

PEOPLE_COLS = ["x1", "y1", "x2", "y2", "conf", "foot_x", "foot_y", "height", "posture", "posture_source"]


def load_frames(cfg):
    """the kept frames with time, day, layout period and split, in the order they are processed"""
    rows = [{"file": Path(line).name, "split": split}
            for split in cfg["order"]
            for line in (Path(cfg["splits"]) / f"{split}.txt").read_text().split()]
    info = pd.read_csv(cfg["frame_info"], usecols=["file", "frame", "timestamp", "day", "period"])
    df = pd.DataFrame(rows).merge(info, on="file", how="left", validate="1:1")
    ts = pd.to_datetime(df.pop("timestamp"))
    df["ts"], df["hour"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S"), ts.dt.hour
    return df


def plain(v):
    """numpy number -> Python number and NaN -> NULL, because SQLite cannot store numpy types"""
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and np.isnan(v) else v


def save_frame(con, source, fr, people, stations):
    """write one frame: its people, the occupancy of each station and the frame row
    (the caller commits, so a frame is never half-saved)"""
    people["station"] = assign(people[["foot_x", "foot_y"]].to_numpy(float), stations)
    counts = people["station"].value_counts()
    has_posture = source == "model"
    con.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(source, fr.frame, *map(plain, row)) for row in
                     people[PEOPLE_COLS + ["station"]].itertuples(index=False)])
    con.executemany("INSERT INTO station_occupancy VALUES (?,?,?,?)",
                    [(source, fr.frame, s["id"], int(counts.get(s["id"], 0))) for s in stations])
    con.execute("INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (source, fr.frame, fr.file, fr.ts, fr.day, fr.hour, fr.period, fr.split, len(people),
                 int((people["posture"] == "seated").sum()) if has_posture else None,
                 int((people["posture"] == "standing").sum()) if has_posture else None,
                 int(people["station"].notna().sum())))


def label_people(boxes):
    """people of one frame from the hand-labelled boxes (no confidence, no posture)"""
    return pd.DataFrame({"x1": boxes["xc"] - boxes["w"] / 2, "y1": boxes["yc"] - boxes["h"] / 2,
                         "x2": boxes["xc"] + boxes["w"] / 2, "y2": boxes["yc"] + boxes["h"] / 2,
                         "conf": None, "foot_x": boxes["foot_x"], "foot_y": boxes["foot_y"],
                         "height": boxes["h"], "posture": None, "posture_source": None}).reset_index(drop=True)


def model_people(img, detector, pose, clf, cfg):
    """people of one frame found by the detector, with their posture"""
    r = detector.predict(img, imgsz=cfg["detector"]["imgsz"], conf=cfg["detector"]["conf"], verbose=False)[0]
    boxes, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    people = pd.DataFrame(boxes, columns=["x1", "y1", "x2", "y2"])
    people["conf"] = conf
    people["foot_x"], people["foot_y"] = (people["x1"] + people["x2"]) / 2, people["y2"]
    people["height"] = people["y2"] - people["y1"]
    if len(people) == 0:
        people["posture"], people["posture_source"] = [], []
        return people
    feats = []
    for box in boxes:
        crop, cbox = crop_person(img, box)
        kxy, kconf = find_pose(pose, crop, cbox)
        feats.append(pose_features(cbox, kxy, kconf))
    people["posture"], people["posture_source"] = predict_posture(clf["model"], clf["threshold"], feats)
    return people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--limit", type=int, help="only this many new model frames (for a quick test)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    frames = load_frames(cfg)
    stations = load_stations(cfg["stations"])
    by_period = stations_by_period(stations)
    replaced = replaced_in_old(stations)
    con = connect(cfg["database"])

    # stations table
    with con:
        con.execute("DELETE FROM stations")
        con.executemany("INSERT INTO stations VALUES (?,?,?,?)",
                        [(s["id"], s["part"], KIND_NAMES[kind_of(s, replaced)], json.dumps(s["polygon"]))
                         for s in stations])

    # source 'labels': the hand-labelled boxes (under a minute, so it is rebuilt every time)
    boxes = pd.read_csv(cfg["labels"])
    boxes = boxes[boxes["name"] == "person"]
    by_file = dict(tuple(boxes.groupby("file")))
    empty = boxes.iloc[:0]
    with con:   # one transaction for all label frames (fast)
        for table in ("frames", "detections", "station_occupancy"):
            con.execute(f"DELETE FROM {table} WHERE source = 'labels'")
        for fr in frames.itertuples(index=False):
            save_frame(con, "labels", fr, label_people(by_file.get(fr.file, empty)), by_period[fr.period])
    print(f"labels: {len(frames)} frames saved")

    # source 'model': detector + posture on every frame not done yet
    with con:   # remove half-written frames from a run that was stopped
        for table in ("detections", "station_occupancy"):
            con.execute(f"DELETE FROM {table} WHERE source = 'model' AND frame NOT IN "
                        "(SELECT frame FROM frames WHERE source = 'model')")
    done = {r[0] for r in con.execute("SELECT frame FROM frames WHERE source = 'model'")}
    todo = frames[~frames["frame"].isin(done)]
    if args.limit is not None:
        todo = todo.head(args.limit)
    print(f"model: {len(done)} frames already done, {len(todo)} to do")
    if len(todo):
        detector, pose = YOLO(cfg["detector"]["weights"]), YOLO(cfg["posture"]["pose_weights"])
        clf = joblib.load(cfg["posture"]["classifier"])
        images = Path(cfg["images"])
        start = time.time()
        try:
            for i, fr in enumerate(todo.itertuples(index=False), 1):
                img = cv2.imread(str(images / fr.file))
                people = model_people(img, detector, pose, clf, cfg)
                with con:   # one transaction per frame, so a stop never leaves half a frame
                    save_frame(con, "model", fr, people, by_period[fr.period])
                if i % 25 == 0 or i == len(todo):
                    per = (time.time() - start) / i
                    print(f"  {i}/{len(todo)} frames ({fr.split}), {per:.1f} s per frame, "
                          f"about {per * (len(todo) - i) / 60:.0f} min left", flush=True)
        except KeyboardInterrupt:
            print("Stopped. Run the same command again to carry on from here.")

    # summaries and a first look at the numbers
    print("Summary tables:", build_metrics(con))
    check = pd.read_sql_query(
        "SELECT f.split, f.source, COUNT(*) AS frames, ROUND(AVG(f.headcount), 2) AS mean_headcount "
        "FROM frames f JOIN (SELECT frame FROM frames WHERE source = 'model') m ON f.frame = m.frame "
        "GROUP BY f.split, f.source ORDER BY f.split, f.source", con)
    print("\nFrames done by the model, mean headcount (labels = hand-labelled people):")
    print(check.to_string(index=False))
    con.close()
    print(f"\nSaved {cfg['database']}")


if __name__ == "__main__":
    main()