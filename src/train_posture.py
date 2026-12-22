"""Train and test the posture step on the labelled crops: box-ratio rule vs pose keypoints + classifier.

Train crops come from 17-19 Feb and test crops from 20 Feb. Crops labelled 'unclear' are left out
of training and testing, but they still count in the pose-failure table.
The choice between logistic regression and random forest is made by 5-fold cross-validation on
the training crops only; the test day is used once, at the end.
If annotations/posture_relabels.csv exists, it also measures how well the two labelling passes agree.

Run from the repo root:
    .venv/Scripts/python src/train_posture.py
"""
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO

from posture import FEATURES, MIN_VISIBLE, box_rule, find_pose, pose_features, predict_posture

SEED = 42
CROPS_CSV = Path("annotations/posture_crops.csv")
LABELS = Path("annotations/posture_labels.csv")
RELABELS = Path("annotations/posture_relabels.csv")
CROPS = Path("data/processed/posture_crops")
RESULTS, FIGURES, MODELS = Path("docs/results"), Path("docs/figures"), Path("models")
BINS, NAMES = [0, 64, 96, 160, 10_000], ["< 64 px", "64–96 px", "96–160 px", "> 160 px"]
CLASSES = ["seated", "standing"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def extract_features(crops):
    """pose keypoints and features for every crop (about 1-2 minutes on the CPU)"""
    pose = YOLO("yolo11n-pose.pt")
    rows = []
    for r in crops.itertuples():
        img = cv2.imread(str(CROPS / f"{r.crop_id}.jpg"))
        box = (r.x1 - r.crop_x1, r.y1 - r.crop_y1, r.x2 - r.crop_x1, r.y2 - r.crop_y1)
        kxy, kconf = find_pose(pose, img, box)
        rows.append({"crop_id": r.crop_id, **pose_features(box, kxy, kconf)})
    return pd.DataFrame(rows)


def tune_threshold(ratio, y):
    """the box-ratio threshold with the best macro-F1 on the given crops"""
    candidates = np.unique(np.round(ratio, 2))
    scores = [f1_score(y, box_rule(ratio, t), average="macro") for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def cv_box_rule(df):
    """cross-validated macro-F1 of the box rule, with the threshold tuned inside each fold"""
    ratio, y = df["box_ratio"].values, df["label"].values
    scores = []
    for tr, va in cv.split(ratio, y):
        t = tune_threshold(ratio[tr], y[tr])
        scores.append(f1_score(y[va], box_rule(ratio[va], t), average="macro"))
    return float(np.mean(scores))


def main():
    for d in (RESULTS, FIGURES, MODELS):
        d.mkdir(parents=True, exist_ok=True)

    # 1. crops + my labels + pose features
    crops = pd.read_csv(CROPS_CSV).merge(pd.read_csv(LABELS), on="crop_id")
    print("Finding pose keypoints in", len(crops), "crops ...")
    crops = crops.merge(extract_features(crops), on="crop_id")
    crops["size"] = pd.cut(crops["box_h"], BINS, labels=NAMES, right=False)
    crops["pose_failed"] = crops["n_visible"] < MIN_VISIBLE
    known = crops[crops["label"] != "unclear"]
    train = known[known["split"] == "train"].reset_index(drop=True)
    test = known[known["split"] == "test"].reset_index(drop=True)
    print(f"Used (seated/standing): train {len(train)} {train['label'].value_counts().to_dict()}, "
          f"test {len(test)} {test['label'].value_counts().to_dict()}")

    # 2. baseline: box-ratio rule, threshold tuned on the training crops
    threshold = tune_threshold(train["box_ratio"].values, train["label"].values)

    # 3. pose + classifier; pick the classifier by cross-validation on the training crops
    models = {
        "pose + logistic regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
        "pose + random forest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                   random_state=SEED)),
    }
    cv_f1 = {"box rule": cv_box_rule(train)}
    for name, m in models.items():
        cv_f1[name] = cross_val_score(m, train[FEATURES], train["label"], cv=cv, scoring="f1_macro").mean()
        m.fit(train[FEATURES], train["label"])
    best = max(models, key=lambda n: cv_f1[n])
    final_name = f"final: {best.replace('pose + ', '')} + box-rule fallback"

    # 4. test day, used once
    y = test["label"].values
    final_pred, source = predict_posture(models[best], threshold, test)
    preds = {"box rule": box_rule(test["box_ratio"], threshold),
             **{name: m.predict(test[FEATURES]) for name, m in models.items()},
             final_name: final_pred}
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    rows = []
    for name, p in preds.items():
        p = np.asarray(p, dtype=object)
        boot_f1 = [f1_score(y[i], p[i], average="macro") for i in boots]
        rows.append({"method": name,
                     "cv macro-F1 (train days)": round(cv_f1[name], 3) if name in cv_f1 else None,
                     "test accuracy": round(accuracy_score(y, p), 3),
                     "test macro-F1": round(f1_score(y, p, average="macro"), 3),
                     "macro-F1 95% CI": "{:.2f}-{:.2f}".format(*np.percentile(boot_f1, [2.5, 97.5])),
                     "seated recall": round(recall_score(y, p, pos_label="seated"), 3),
                     "standing recall": round(recall_score(y, p, pos_label="standing"), 3)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "posture_results.csv", index=False)
    print(f"\nBox rule: standing if box height / width >= {threshold:.2f}")
    print(f"Classifier chosen by cross-validation: {best}")
    print(f"Final method used the pose on {np.mean(source == 'pose'):.0%} of test crops, the box rule on the rest\n")
    print(table.to_string(index=False))

    # 5. confusion matrix of the final method
    cm = confusion_matrix(y, final_pred.astype(str), labels=CLASSES)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("hand label")
    ax.set_title(f"Posture on the test day ({len(y)} crops)", loc="left", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIGURES / "posture_confusion.png", dpi=150)
    plt.close()

    # 6. where pose fails, and where I could not judge posture myself (all crops)
    by_size = crops.groupby("size", observed=False).agg(
        crops=("crop_id", "size"),
        pose_failed=("pose_failed", "mean"),
        labelled_unclear=("label", lambda s: (s == "unclear").mean())).round(3)
    by_size.to_csv(RESULTS / "posture_by_height.csv")
    print("\nBy person size (all", len(crops), "crops):")
    print(by_size.to_string())

    x, w = np.arange(len(NAMES)), 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, by_size["pose_failed"], w - 0.02, color="#257de0", label="pose model failed")
    ax.bar(x + w / 2, by_size["labelled_unclear"], w - 0.02, color="#f47230", label="labelled unclear by hand")
    ax.set_xticks(x, [f"{n}\n({c} crops)" for n, c in zip(NAMES, by_size["crops"])])
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of crops")
    ax.set_xlabel("person box height in the full frame (small = far from the camera)")
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    ax.set_title("Far workers: the pose model fails more often and posture is hard to judge by eye", loc="left")
    plt.tight_layout()
    plt.savefig(FIGURES / "posture_by_height.png", dpi=150)
    plt.close()

    # 7. save what the pipeline needs
    joblib.dump({"model": models[best], "name": best, "threshold": threshold,
                 "features": FEATURES, "min_visible": MIN_VISIBLE}, MODELS / "posture_clf.joblib")
    print(f"\nSaved {MODELS / 'posture_clf.joblib'}, 2 tables in {RESULTS}, 2 figures in {FIGURES}")

    # 8. self-agreement of my labels (only after the re-label pass)
    if RELABELS.exists():
        a = pd.read_csv(LABELS).merge(pd.read_csv(RELABELS), on="crop_id", suffixes=("_first", "_second"))
        agree = pd.DataFrame([{"crops relabelled": len(a),
                               "same label": round((a["label_first"] == a["label_second"]).mean(), 3),
                               "cohen kappa": round(cohen_kappa_score(a["label_first"], a["label_second"]), 3)}])
        agree.to_csv(RESULTS / "posture_agreement.csv", index=False)
        print("\nLabel self-agreement:\n" + agree.to_string(index=False))
    else:
        print("\nNo re-labels yet. Later: run label_posture.py --relabel, then run this script again.")


if __name__ == "__main__":
    main()