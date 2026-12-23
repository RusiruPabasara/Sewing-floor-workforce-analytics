# CCTV-Based Workforce Presence and Station-Utilization Analytics

CS5998 Capstone, MSc Data Science & AI, University of Moratuwa.

## Problem
Sewing lines depend on operators being present at their stations, but
biometric systems only record building entry and exit. This project turns
fixed-camera CCTV frames into workforce metrics: timestamp OCR, worker
detection, posture (seated vs standing/moving), station occupancy, hourly
analytics, a Streamlit dashboard and a local LLM assistant.

## Dataset
"Sewing Computer Vision Dataset" by linemanual10, Roboflow Universe,
licensed CC BY 4.0.
https://universe.roboflow.com/linemanual10/sewing-0kfql

## Main results
Test day (20 Feb), never used for training or for choosing a model. Tables in `docs/results/`, figures in `docs/figures/`.
- Detection: fine-tuned YOLO11n at 640, mAP50-95 0.435 vs 0.080 for the pretrained COCO model.
- Posture: pose and position features + random forest (box rule when the pose fails), macro-F1 0.893
  vs 0.801 for the box-ratio rule, on 81 hand-labelled test crops.
- Headcount: MAE 1.11 people per frame (bias +0.14) vs 7.08 for the training-day mean.
- Station occupancy: F1 0.858 vs 0.531 for each station's usual state; hourly occupancy MAE 0.060.
- Assistant (40 questions, local qwen2.5:3b through Ollama): tool-calling agent 33/40 correct, template 34/40,
  naive prompting 15/40; the agent's median answer time is 20.8 s on the laptop CPU.

## Data preparation
- Timestamps: template OCR, 3,997 / 4,000 frames within 1 s (50/50 hand-checked).
- Periods (`configs/periods.json`): old layout (17 Feb), pre-shift (18 Feb 06:00–07:18),
  changeover (18 Feb 07:19–07:45, front-centre line rebuilt), new layout (from 18 Feb 07:45).
- Near-duplicates: phash (64-bit) was tested first but is too coarse for this wide view:
  frames it called identical still had 2–9% of pixels changed while people worked.
  Pixel change is used instead (480×270 grey, blurred, clock masked): a frame is a repeat if
  ≤ 0.25% of pixels changed since the last kept frame. 131 frames removed, all empty floor
  before/after the shift; none in working time.
- Split by whole day (never random): train = 17–19 Feb (2,626), val = 21 Feb (496),
  test = 20 Feb (747). Lists in `configs/splits/`, YOLO file `configs/data_split.yaml`.

## How to run
Windows PowerShell, from the repo root. Python 3.9; the pipeline, dashboard and assistant run on a CPU.
Detector training ran on Google Colab (T4 GPU).

**1. Setup**
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**2. Data.** Download the dataset above from Roboflow in YOLOv8 format and unzip it into `data/raw`,
so that `data/raw/data.yaml`, `data/raw/train/images` and `data/raw/train/labels` exist. `data/` is not in git.

**3. Data preparation** (writes `data/processed/`)
```
.venv\Scripts\python src\build_templates.py    # digit templates for the timestamp OCR
.venv\Scripts\python src\read_timestamps.py    # timestamps.csv
.venv\Scripts\python src\dedup_frames.py       # dedup.csv
.venv\Scripts\python src\make_splits.py        # configs/splits (already in git)
```
The digit names are in `configs/digit_labels.json`; compare them with `data/processed/cluster_montage.png`,
because the cluster numbers can change with another scikit-learn version.
Then run `notebooks/EDA.ipynb`: it also writes `data/processed/boxes.csv` (the hand-labelled people used for
the posture crops, the stations and the validation).
**4. Detector.** Weights are not in git. Download `detector_640_v2.pt` and `detector_960_v1.pt` from the
v1.0 release into `models/`, or retrain with `notebooks/Detection_v2.ipynb` on Colab (Roboflow API key in
Colab Secrets as `ROBOFLOW_API_KEY`) and copy the two `best.pt` files to `models/detector_640_v2.pt` and
`models/detector_960_v1.pt`. The pose model `yolo11n-pose.pt` is downloaded by ultralytics on first use.

**5. Posture** (only to retrain; `models/posture_clf.joblib` is in git)
```
.venv\Scripts\python src\sample_posture_crops.py   # crop images for annotations/posture_crops.csv (seed 42)
.venv\Scripts\python src\train_posture.py          # models/posture_clf.joblib, docs/results/posture_*.csv
```
Stations are in `configs/stations.json`; `src/stations.py` checks them and `src/draw_stations.py` redraws them.

**6. Pipeline** (about 2.5 h for 3,869 frames; it can be stopped with Ctrl+C and started again)
```
.venv\Scripts\python src\run_pipeline.py --config configs\pipeline.yaml --limit 50   # quick test
.venv\Scripts\python src\run_pipeline.py --config configs\pipeline.yaml             # all frames -> floor.db
```

**7. Validation and the 640 vs 960 comparison**
```
.venv\Scripts\python src\validate.py
.venv\Scripts\python src\run_pipeline.py --config configs\pipeline_960.yaml   # val + test days only
.venv\Scripts\python src\compare_pipelines.py
```

**8. Dashboard**
```
.venv\Scripts\streamlit run app\dashboard.py
```

**9. Assistant evaluation.** Install Ollama, then:
```
ollama pull qwen2.5:3b
.venv\Scripts\python src\assistant\evaluate.py --fresh   # about 25 min; eval/results.csv, docs/results/assistant_*.csv
```
