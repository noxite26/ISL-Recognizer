from pathlib import Path
import csv
import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "ISL_Dataset"
MODEL = ROOT / "models" / "hand_landmarker.task"
OUTPUT = ROOT / "output" / "landmarks.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not DATASET.is_dir():
    raise SystemExit(f"Dataset folder not found: {DATASET}")

if not MODEL.is_file():
    raise SystemExit(f"MediaPipe model not found: {MODEL}")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL)),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
)

images = sorted(
    p for p in DATASET.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
)

if not images:
    raise SystemExit(f"No images found in {DATASET}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

successful = 0
skipped = 0
errors = 0
class_counts = {}

with HandLandmarker.create_from_options(options) as landmarker:
    with OUTPUT.open("w", newline="") as f:
        writer = csv.writer(f)

        feature_names = [
            f"{axis}{i}"
            for i in range(21)
            for axis in ("x", "y", "z")
        ]
        writer.writerow(["label", "image_path", *feature_names])

        for index, path in enumerate(images, start=1):
            label = path.relative_to(DATASET).parts[0]

            image_bgr = cv2.imread(str(path))
            if image_bgr is None:
                print(f"[Unreadable] {path}")
                errors += 1
                continue

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(image_rgb),
            )

            try:
                result = landmarker.detect(mp_image)
            except Exception as exc:
                print(f"[Error] {path}: {exc}")
                errors += 1
                continue

            if not result.hand_landmarks:
                skipped += 1
                continue

            # MediaPipe returns 21 landmarks with normalized x, y, z.
            landmarks = result.hand_landmarks[0]
            features = [
                coordinate
                for point in landmarks
                for coordinate in (point.x, point.y, point.z)
            ]

            writer.writerow([
                label,
                str(path.relative_to(ROOT)),
                *features,
            ])

            successful += 1
            class_counts[label] = class_counts.get(label, 0) + 1

            if index % 50 == 0 or index == len(images):
                print(f"Processed {index}/{len(images)} images")

print("\n--- Extraction summary ---")
print(f"Total images:          {len(images)}")
print(f"Landmarks extracted:   {successful}")
print(f"No hand detected:      {skipped}")
print(f"Unreadable/errors:     {errors}")
print(f"CSV saved to:          {OUTPUT}")

print("\nSuccessful images per class:")
for label, count in sorted(class_counts.items()):
    print(f"{label}: {count}")
