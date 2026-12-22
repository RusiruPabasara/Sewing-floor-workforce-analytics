"""10-minute and hourly summaries, built from the frames and station_occupancy tables.

  headcount       people found in a frame (mean and max over the period)
  seated share    seated people / people with a posture (model source only; the labels have no posture)
  occupancy       share of the stations that exist in that layout with at least one person at them
  station_hourly  for each station and hour: share of frames with someone at the station

Runs at the end of src/run_pipeline.py. To rebuild only the summaries:
    .venv/Scripts/python src/metrics.py
"""
import pandas as pd

from db import connect


def build_metrics(con):
    frames = pd.read_sql_query("SELECT * FROM frames", con, parse_dates=["ts"])
    occ = pd.read_sql_query("SELECT source, frame, station, people FROM station_occupancy", con)
    occ["occupied"] = occ["people"] > 0

    # occupancy of each frame = occupied stations / stations in that layout (none before the shift)
    per_frame = occ.groupby(["source", "frame"]).agg(stations=("station", "size"),
                                                     occupied=("occupied", "sum")).reset_index()
    f = frames.merge(per_frame, on=["source", "frame"], how="left")
    f["occupancy"] = f["occupied"] / f["stations"]
    f["slot"] = f["ts"].dt.floor("10min").dt.strftime("%Y-%m-%d %H:%M")

    def summary(keys):
        out = f.groupby(keys).agg(period=("period", lambda s: s.mode().iat[0]), frames=("frame", "size"),
                                  headcount=("headcount", "mean"), headcount_max=("headcount", "max"),
                                  seated=("seated", "sum"), standing=("standing", "sum"),
                                  occupancy=("occupancy", "mean")).reset_index()
        out["seated_share"] = out["seated"] / (out["seated"] + out["standing"])   # pooled over all people
        return out.drop(columns=["seated", "standing"]).round(3)

    tables = {"metrics_10min": summary(["source", "day", "slot"]),
              "metrics_hourly": summary(["source", "day", "hour"])}

    st = occ.merge(frames[["source", "frame", "day", "hour"]], on=["source", "frame"])
    tables["station_hourly"] = (st.groupby(["source", "day", "hour", "station"])
                                  .agg(frames=("frame", "size"), occupied_share=("occupied", "mean"),
                                       people_mean=("people", "mean")).reset_index().round(3))
    for name, table in tables.items():
        table.to_sql(name, con, if_exists="replace", index=False)
    return {name: len(table) for name, table in tables.items()}


if __name__ == "__main__":
    con = connect()
    print("Rows written:", build_metrics(con))
    con.close()