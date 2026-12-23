"""Remove double boxes: a smaller box drawn inside the box of the same person.

A box is dropped when more than NESTED_SHARE of it lies inside a more confident box.
Run on its own, it applies the same rule to an existing database and keeps a backup copy.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from db import DB, connect
from metrics import build_metrics

NESTED_SHARE = 0.8


def keep_not_nested(boxes, conf, share=NESTED_SHARE):
    """True for each box that is kept; boxes are (x1, y1, x2, y2), the more confident box always wins"""
    boxes, conf = np.asarray(boxes, float).reshape(-1, 4), np.asarray(conf, float)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = np.zeros(len(boxes), bool)
    for i in np.argsort(-conf, kind="stable"):
        j = np.flatnonzero(keep)
        w = np.clip(np.minimum(boxes[i, 2], boxes[j, 2]) - np.maximum(boxes[i, 0], boxes[j, 0]), 0, None)
        h = np.clip(np.minimum(boxes[i, 3], boxes[j, 3]) - np.maximum(boxes[i, 1], boxes[j, 1]), 0, None)
        keep[i] = not np.any(w * h / np.minimum(area[i], area[j]) > share)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DB))
    args = ap.parse_args()
    path = Path(args.db)
    backup = path.with_name(path.stem + "_before_nested.db")
    if not backup.exists():
        shutil.copy(path, backup)
        print("Copy of the database kept as", backup)

    con = connect(path)
    rows = con.execute("SELECT rowid, frame, x1, y1, x2, y2, conf FROM detections WHERE source = 'model' "
                       "ORDER BY frame").fetchall()
    data = np.array([r[1:] for r in rows], float)
    rowids = np.array([r[0] for r in rows])
    drop, frames = [], set()
    for frame in np.unique(data[:, 0]):
        idx = np.flatnonzero(data[:, 0] == frame)
        keep = keep_not_nested(data[idx, 1:5], data[idx, 5])
        if not keep.all():
            drop += rowids[idx[~keep]].tolist()
            frames.add(int(frame))
    print(f"{len(drop)} double boxes in {len(frames)} frames")

    with con:   # one transaction: remove the boxes, then recount the frames they were in
        con.executemany("DELETE FROM detections WHERE rowid = ?", [(r,) for r in drop])
        con.execute("CREATE TEMP TABLE changed (frame INTEGER PRIMARY KEY)")
        con.executemany("INSERT INTO changed VALUES (?)", [(f,) for f in frames])
        con.execute("""UPDATE station_occupancy SET people = (SELECT COUNT(*) FROM detections d
                       WHERE d.source = 'model' AND d.frame = station_occupancy.frame
                       AND d.station = station_occupancy.station)
                       WHERE source = 'model' AND frame IN (SELECT frame FROM changed)""")
        con.execute("""UPDATE frames SET
                       headcount = (SELECT COUNT(*) FROM detections d
                                    WHERE d.source = 'model' AND d.frame = frames.frame),
                       seated = (SELECT COUNT(*) FROM detections d
                                 WHERE d.source = 'model' AND d.frame = frames.frame AND d.posture = 'seated'),
                       standing = (SELECT COUNT(*) FROM detections d
                                   WHERE d.source = 'model' AND d.frame = frames.frame AND d.posture = 'standing'),
                       at_station = (SELECT COUNT(station) FROM detections d
                                     WHERE d.source = 'model' AND d.frame = frames.frame)
                       WHERE source = 'model' AND frame IN (SELECT frame FROM changed)""")
    print("Summary tables:", build_metrics(con))
    con.close()
    print("Saved", path)


if __name__ == "__main__":
    main()