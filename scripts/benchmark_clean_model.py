from pathlib import Path
import csv
import json
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT_CSV = ROOT / "reports" / "dataset_audit" / "clean_group_split.csv"
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
OUT_DIR = ROOT / "output" / "benchmark_clean"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_and_normalize(hand_landmarks):
    detected = [
        np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
        for hand in hand_landmarks
    ]
    detected.sort(key=lambda pts: float(pts[0, 0]))

    points = np.zeros((2, 21, 3), dtype=np.float32)
    present = np.zeros(2, dtype=np.float32)
    for i, hand in enumerate(detected[:2]):
        points[i] = hand
        present[i] = 1.0

    active = np.flatnonzero(present > 0)
    if len(active) == 0:
        return None, 0

    origin = points[active, 0, :].mean(axis=0)
    points = points - origin
    scale = np.linalg.norm(points[active], axis=2).max()
    if scale > 1e-8:
        points /= scale

    for i in range(2):
        if present[i] == 0:
            points[i] = 0.0

    return np.concatenate([points.flatten(), present]), int(present.sum())


def main():
    split_df = pd.read_csv(SPLIT_CSV)
    train_groups = set(split_df.loc[split_df["split"] == "train", "dhash_group"])
    test_groups = set(split_df.loc[split_df["split"] == "test", "dhash_group"])
    overlap = train_groups & test_groups
    assert len(overlap) == 0, f"Group overlap detected: {len(overlap)}"

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
    )

    feat_cols = [f"f{i}" for i in range(128)]
    landmarks_rows = []
    failed_rows = []

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        for row in split_df.itertuples(index=False):
            img_path = ROOT / row.image_path
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                failed_rows.append({
                    "image_path": row.image_path,
                    "class": row._1,
                    "dhash_group": row.dhash_group,
                    "split": row.split,
                    "reason": "unreadable_image",
                })
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            res = landmarker.detect(mp_img)
            if not res.hand_landmarks:
                failed_rows.append({
                    "image_path": row.image_path,
                    "class": row._1,
                    "dhash_group": row.dhash_group,
                    "split": row.split,
                    "reason": "zero_hands_detected",
                })
                continue

            feats, hand_count = extract_and_normalize(res.hand_landmarks)
            if feats is None:
                failed_rows.append({
                    "image_path": row.image_path,
                    "class": row._1,
                    "dhash_group": row.dhash_group,
                    "split": row.split,
                    "reason": "normalization_failed",
                })
                continue

            landmarks_rows.append({
                "image_path": row.image_path,
                "label": row._1,
                "dhash_group": row.dhash_group,
                "split": row.split,
                "hands_detected": hand_count,
                **{f"f{i}": float(feats[i]) for i in range(128)},
            })

    lm_df = pd.DataFrame(landmarks_rows)
    lm_df.to_csv(OUT_DIR / "clean_landmarks.csv", index=False)
    pd.DataFrame(failed_rows).to_csv(OUT_DIR / "failed_detections.csv", index=False)

    train_df = lm_df[lm_df["split"] == "train"]
    test_df = lm_df[lm_df["split"] == "test"]

    X_train = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].astype(str).to_numpy()
    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)
    y_test = test_df["label"].astype(str).to_numpy()

    clf_params = {
        "n_estimators": 300,
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "random_state": 42,
        "n_jobs": -1,
    }
    model = RandomForestClassifier(**clf_params)
    model.fit(X_train, y_train)
    joblib.dump(model, OUT_DIR / "random_forest_clean_benchmark.joblib")

    y_pred = model.predict(X_test)
    labels = sorted(np.unique(np.concatenate([y_train, y_test])))

    acc = float(accuracy_score(y_test, y_pred))
    macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    # One-hand vs two-hand test accuracy
    one_hand_mask = test_df["hands_detected"].to_numpy() == 1
    two_hand_mask = test_df["hands_detected"].to_numpy() == 2
    one_hand_acc = float(accuracy_score(y_test[one_hand_mask], y_pred[one_hand_mask])) if one_hand_mask.any() else None
    two_hand_acc = float(accuracy_score(y_test[two_hand_mask], y_pred[two_hand_mask])) if two_hand_mask.any() else None

    cls_rep_txt = classification_report(y_test, y_pred, labels=labels, digits=4, zero_division=0)
    cls_rep_dict = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
    (OUT_DIR / "classification_report.txt").write_text(cls_rep_txt)
    (OUT_DIR / "classification_report.json").write_text(json.dumps(cls_rep_dict, indent=2))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(OUT_DIR / "confusion_matrix.csv")

    metrics = {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "one_hand_test_accuracy": one_hand_acc,
        "one_hand_test_count": int(one_hand_mask.sum()),
        "two_hand_test_accuracy": two_hand_acc,
        "two_hand_test_count": int(two_hand_mask.sum()),
        "effective_train_samples": int(len(train_df)),
        "effective_test_samples": int(len(test_df)),
        "failed_detections_total": int(len(failed_rows)),
        "failed_detections_train": int(sum(1 for r in failed_rows if r["split"] == "train")),
        "failed_detections_test": int(sum(1 for r in failed_rows if r["split"] == "test")),
        "dhash_group_overlap": 0,
    }
    (OUT_DIR / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT_DIR / "training_config.json").write_text(json.dumps({
        "split_csv": str(SPLIT_CSV.relative_to(ROOT)),
        "hand_landmarker_model": str(HAND_MODEL.relative_to(ROOT)),
        "classifier": "RandomForestClassifier",
        "hyperparameters": clf_params,
        "feature_count": 128,
    }, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
