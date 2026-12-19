from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "output" / "landmarks.csv"
MODEL_DIR = ROOT / "output" / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
feature_cols = [
    c for c in df.columns if c not in ("label", "image_path")
]

if len(feature_cols) != 63:
    raise SystemExit(f"Expected 63 landmark features, got {len(feature_cols)}")

df = df.dropna(subset=["label", *feature_cols]).copy()

def get_features(row):
    # 21 landmarks, each with x, y, z
    points = np.asarray(row, dtype=np.float32).reshape(21, 3)

    # Make wrist the origin and normalize overall hand scale.
    points -= points[0].copy()
    scale = np.linalg.norm(points, axis=1).max()
    if scale > 1e-8:
        points /= scale

    coordinates = points.flatten()

    # Angles at finger joints using vectors from each joint.
    # Landmark indices follow MediaPipe's hand landmark topology.
    chains = [
        [1, 2, 3, 4],       # thumb
        [0, 5, 6, 7, 8],    # index
        [0, 9, 10, 11, 12], # middle
        [0, 13, 14, 15, 16],# ring
        [0, 17, 18, 19, 20] # pinky
    ]

    angles = []
    for chain in chains:
        for i in range(1, len(chain) - 1):
            a, b, c = points[chain[i-1]], points[chain[i]], points[chain[i+1]]
            v1 = a - b
            v2 = c - b
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)

            if denom < 1e-8:
                angle = 0.0
            else:
                cosine = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
                angle = np.arccos(cosine)

            angles.append(angle)

    return coordinates, np.asarray(angles, dtype=np.float32)

all_features = [get_features(row) for row in df[feature_cols].to_numpy()]
X_coordinates = np.stack([item[0] for item in all_features])
X_combined = np.stack([
    np.concatenate([item[0], item[1]]) for item in all_features
])
y = df["label"].astype(str).to_numpy()

# Use the same split for a fair comparison.
indices = np.arange(len(y))
train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

def make_model():
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

results = {}

for name, X in [
    ("coordinates", X_coordinates),
    ("coordinates_angles", X_combined),
]:
    model = make_model()
    model.fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])

    accuracy = accuracy_score(y[test_idx], pred)
    macro_f1 = f1_score(y[test_idx], pred, average="macro", zero_division=0)

    print(f"\n{'=' * 55}")
    print(f"Model: {name}")
    print(f"Features: {X.shape[1]}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1: {macro_f1:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y[test_idx], pred, zero_division=0
    ))

    results[name] = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "feature_count": int(X.shape[1]),
    }

    if name == "coordinates_angles":
        joblib.dump(model, MODEL_DIR / "random_forest_angles.joblib")
        pd.DataFrame(
            confusion_matrix(y[test_idx], pred, labels=model.classes_),
            index=model.classes_,
            columns=model.classes_,
        ).to_csv(MODEL_DIR / "confusion_matrix_angles.csv")

        with (MODEL_DIR / "metadata_angles.json").open("w") as f:
            json.dump({
                "classes": model.classes_.tolist(),
                "feature_count": int(X.shape[1]),
                "landmark_count": 21,
                "feature_type": "wrist-relative normalized coordinates + joint angles",
                "test_accuracy": float(accuracy),
                "macro_f1": float(macro_f1),
                "random_state": 42,
            }, f, indent=2)

with (MODEL_DIR / "comparison.json").open("w") as f:
    json.dump(results, f, indent=2)

print("\nComparison saved to:", MODEL_DIR / "comparison.json")
print("Angle model saved to:", MODEL_DIR / "random_forest_angles.joblib")
