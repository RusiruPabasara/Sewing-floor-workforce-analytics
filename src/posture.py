"""Seated or standing for one person box: pose keypoints, pose and position features, and the box-ratio rule."""
import numpy as np
import pandas as pd

PAD = 0.25        # space around the box when cutting a crop (same as the labelled crops)
VIS = 0.5         # a keypoint counts as visible at this confidence or above
MIN_VISIBLE = 6   # fewer visible keypoints than this = pose failed, so the box rule decides
POSE_IMGSZ = 320  # crops are small, so the pose model sees them enlarged to 320 px

# COCO keypoint numbers
HEAD, SHOULDERS, HIPS, KNEES, ANKLES = [0, 1, 2, 3, 4], [5, 6], [11, 12], [13, 14], [15, 16]
HIP_ANGLE = [(5, 11, 13), (6, 12, 14)]     # shoulder-hip-knee, left and right side
KNEE_ANGLE = [(11, 13, 15), (12, 14, 16)]  # hip-knee-ankle, left and right side

POSE_COLS = ["n_visible", "kp_conf", "head_y", "shoulder_y", "hip_y", "knee_y", "ankle_y",
             "torso", "thigh_drop", "hip_angle", "knee_angle"]
POSITION_COLS = ["foot_x_rel", "foot_y_rel"]   # where the person is in the frame (fixed camera)
FEATURES = ["box_ratio"] + POSE_COLS + POSITION_COLS


def crop_person(img, box, pad=PAD):
    """cut one person out of a frame with some space around them;
    returns the crop and the person's box inside the crop"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cy1 = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h))
    cx2, cy2 = int(min(W, x2 + pad * w)), int(min(H, y2 + pad * h))
    return img[cy1:cy2, cx1:cx2], (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)


def box_iou(a, b):
    """overlap of two boxes (x1, y1, x2, y2), from 0 (none) to 1 (same box)"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_pose(pose_model, crop, box):
    """run the pose model on a crop and return the 17 keypoints (xy in crop pixels, confidence)
    of the person who matches the box, or (None, None) when no pose matches it"""
    # we already know a person is there, so weak pose detections (conf 0.1) are accepted
    r = pose_model.predict(crop, imgsz=POSE_IMGSZ, conf=0.1, verbose=False)[0]
    if r.keypoints is None or r.keypoints.conf is None or len(r.boxes) == 0:
        return None, None
    ious = [box_iou(b, box) for b in r.boxes.xyxy.cpu().numpy()]
    best = int(np.argmax(ious))
    if ious[best] < 0.3:   # the pose found belongs to a neighbour, not our person
        return None, None
    return r.keypoints.xy[best].cpu().numpy(), r.keypoints.conf[best].cpu().numpy()


def pose_features(box, kxy=None, kconf=None):
    """posture features for one person. Heights are measured inside the person box
    (0 = top edge, 1 = bottom edge), so near and far people can be compared."""
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    f = dict.fromkeys(POSE_COLS, np.nan)
    f["box_ratio"] = h / w
    f["n_visible"] = 0
    if kxy is None:
        return f
    vis = kconf >= VIS
    ny = (kxy[:, 1] - y1) / h

    def mean_y(idx):
        idx = [i for i in idx if vis[i]]
        return float(np.mean(ny[idx])) if idx else np.nan

    def mean_angle(triples):
        vals = []
        for a, b, c in triples:
            if vis[a] and vis[b] and vis[c]:
                v1, v2 = kxy[a] - kxy[b], kxy[c] - kxy[b]
                cos = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                vals.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        return float(np.mean(vals)) if vals else np.nan

    f.update(n_visible=int(vis.sum()), kp_conf=float(kconf.mean()),
             head_y=mean_y(HEAD), shoulder_y=mean_y(SHOULDERS), hip_y=mean_y(HIPS),
             knee_y=mean_y(KNEES), ankle_y=mean_y(ANKLES),
             hip_angle=mean_angle(HIP_ANGLE), knee_angle=mean_angle(KNEE_ANGLE))
    f["torso"] = f["hip_y"] - f["shoulder_y"]       # upright body = long torso in the box
    f["thigh_drop"] = f["knee_y"] - f["hip_y"]      # sitting = thighs flat, knees near hip height
    return f


def position_features(frame_box, width=1920, height=1080):
    """where the person stands in the camera picture (0-1 from the left and from the top).
    The camera never moves, so this tells the classifier, for example, that people in the
    aisles usually stand and that people near the picture edges look stretched."""
    x1, y1, x2, y2 = frame_box
    return {"foot_x_rel": (x1 + x2) / 2 / width, "foot_y_rel": y2 / height}


def box_rule(box_ratio, threshold):
    """baseline without pose: a tall, narrow box (height / width >= threshold) means standing"""
    return np.where(np.asarray(box_ratio) >= threshold, "standing", "seated")


def predict_posture(clf, threshold, feats):
    """final posture: the classifier when the pose is usable, the box rule when it is not.
    Returns the labels and where each label came from ('pose' or 'box_rule')."""
    feats = pd.DataFrame(feats)
    pose_ok = (feats["n_visible"] >= MIN_VISIBLE).values
    pred = box_rule(feats["box_ratio"], threshold).astype(object)
    if pose_ok.any():
        pred[pose_ok] = clf.predict(feats.loc[pose_ok, FEATURES])
    return pred, np.where(pose_ok, "pose", "box_rule")