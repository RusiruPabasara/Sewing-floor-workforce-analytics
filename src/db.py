"""The SQLite database that holds the pipeline results (data/processed/floor.db).

Tables written by src/run_pipeline.py, one row per ...
  stations            station: its part, the layouts it exists in and its polygon
  frames              frame and source: time, layout period, split, headcount, seated, standing
  detections          person in a frame: box, confidence, foot point, posture, station
  station_occupancy   station in a frame (only stations that exist in that frame's layout): people there
Tables written by src/metrics.py:
  metrics_10min       10 minutes: frames, mean and max headcount, seated share, station occupancy
  metrics_hourly      the same per hour
  station_hourly      station and hour: share of frames occupied, mean people
source = 'model' (detector + posture model) or 'labels' (hand-labelled boxes, no posture),
so the model can be checked against the labels with one query.
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DB = Path("data/processed/floor.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS stations (
    station TEXT PRIMARY KEY, part TEXT, layouts TEXT, polygon TEXT);
CREATE TABLE IF NOT EXISTS frames (
    source TEXT, frame INTEGER, file TEXT, ts TEXT, day TEXT, hour INTEGER, period TEXT, split TEXT,
    headcount INTEGER, seated INTEGER, standing INTEGER, at_station INTEGER,
    PRIMARY KEY (source, frame));
CREATE TABLE IF NOT EXISTS detections (
    source TEXT, frame INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL, conf REAL,
    foot_x REAL, foot_y REAL, height REAL, posture TEXT, posture_source TEXT, station TEXT);
CREATE TABLE IF NOT EXISTS station_occupancy (
    source TEXT, frame INTEGER, station TEXT, people INTEGER,
    PRIMARY KEY (source, frame, station));
CREATE INDEX IF NOT EXISTS detections_frame ON detections (source, frame);
"""


def connect(path=DB):
    """open the database for writing (creates the tables the first time)"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def query(sql, params=(), path=DB):
    """run a SELECT in read-only mode and return a table (for the dashboard and the assistant)"""
    with closing(sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)) as con:
        return pd.read_sql_query(sql, con, params=params)