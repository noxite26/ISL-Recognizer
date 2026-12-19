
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

CSV_PATH = ROOT / "output" / "external_alphabet_two_hand.csv"
MODEL_DIR = ROOT / "output" / "model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(CSV_PATH)

# Extract the 126 landmark coordinate columns.
coordinate_cols = [
    f"{side}_{axis}{i}"
    for side in ("hand1", "hand2")
    for i in range(21)
    for axis in ("x", "y", "z")
]

presence_cols = ["hand1_present", "hand2_present"]

required_cols = ["label", *coordinate_cols, *presence_cols]

if not all(col in df.columns for col in required_cols):
    raise SystemExit("CSV columns do not match the expected format.")

df = df.dropna(subset=required_cols).copy()

def normalize_sample(row):
    points = np.asarray(
        [row[col] for col in coordinate_cols],
        dtype=np.float32,
    ).reshape(2, 21, 3)

    present = np.asarray(
        [row[col] for col in presence_cols],
        dtype=np.float32,
    )

    active = np.flatnonzero(present > 0)

    if len(active) == 0:
        return None

    # For two hands, use the midpoint between the wrists
    # as the origin. For one hand, use its wrist.
    wrists = points[active, 0, :]
    origin = wrists.mean(axis=0)

    points = points - origin

    # Normalize by the maximum distance from the origin.
    active_points = points[active]
    scale = np.linalg.norm(active_points, axis=2).max()

    if scale > 1e-8:
        points /= scale

    # Preserve missing-hand zeros and append presence indicators.
    points[1 - int(present[1] > 0)] = (
        0 if not present[1 - int(present[1] > 0)] else
        points[1 - int(present[1] > 0)]
    )

    return np.concatenate([
        points.flatten(),
        present,
    ])

print("Normalizing landmarks...")

X_list = []

for _, row in df.iterrows():
    features = normalize_sample(row)

    if features is not None:
        X_list.append(features)
    else:
        X_list.append(np.zeros(128, dtype=np.float32))

X = np.stack(X_list)
y = df["label"].astype(str).to_numpy()

print("Samples:", len(X))
print("Features:", X.shape[1])
print("Classes:", len(np.unique(y)))
print("\nClass distribution:")
print(pd.Series(y).value_counts().sort_index().to_string())

# Stratified split keeps the class proportions similar.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining Random Forest...")
model = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

print("Evaluating model...")
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0,
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0,
)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy:   {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1:   {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0,
))

model_path = MODEL_DIR / "random_forest_two_hand.joblib"
joblib.dump(model, model_path)

pd.DataFrame(
    confusion_matrix(y_test, predictions, labels=model.classes_),
    index=model.classes_,
    columns=model.classes_,
).to_csv(MODEL_DIR / "confusion_matrix_two_hand.csv")

metadata = {
    "classes": model.classes_.tolist(),
    "feature_count": int(X.shape[1]),
    "landmark_count_per_hand": 21,
    "hand_count": 2,
    "feature_type": "two-hand wrist-centered normalized coordinates",
    "presence_features": 2,
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "test_accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "random_state": 42,
}

with (MODEL_DIR / "metadata_two_hand.json").open("w") as file:
    json.dump(metadata, file, indent=2)

print("\nModel saved:", model_path)
print("Metadata saved.")
print("Confusion matrix saved.")

