from pathlib import Path
import csv
import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "External_Alphabet" / "Training"
MODEL = ROOT / "models" / "hand_landmarker.task"
OUTPUT = ROOT / "output" / "external_alphabet_two_hand.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not DATASET.is_dir():
    raise SystemExit(f"Dataset not found: {DATASET}")

if not MODEL.is_file():
    raise SystemExit(f"MediaPipe model not found: {MODEL}")

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
)

images = sorted(
    p for p in DATASET.rglob("*")
    if p.is_file() and p.suffix.lower() in EXTENSIONS
)

if not images:
    raise SystemExit("No images found.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Each hand: 21 landmarks x 3 coordinates = 63 features.
hand_feature_names = [
    f"{side}_{axis}{i}"
    for side in ("hand1", "hand2")
    for i in range(21)
    for axis in ("x", "y", "z")
]

header = [
    "label",
    "image_path",
    "hand1_present",
    "hand2_present",
    *hand_feature_names,
]

successful = 0
skipped = 0
errors = 0
hand_counts = {0: 0, 1: 0, 2: 0}
class_counts = {}

print(f"Images to process: {len(images)}")
print("Starting two-hand landmark extraction...")

with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    with OUTPUT.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)

        for index, path in enumerate(images, start=1):
            label = path.relative_to(DATASET).parts[0]

            image = cv2.imread(str(path))

            if image is None:
                errors += 1
                continue

            try:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb),
                )

                result = detector.detect(mp_image)

            except Exception as exc:
                print(f"\n[Error] {path}: {exc}")
                errors += 1
                continue

            detected = []

            if result.hand_landmarks:
                for hand in result.hand_landmarks:
                    points = np.array(
                        [[p.x, p.y, p.z] for p in hand],
                        dtype=np.float32,
                    )
                    detected.append(points)

            count = len(detected)
            hand_counts[count] += 1

            if count == 0:
                skipped += 1
                continue

            # Sort by wrist x-coordinate:
            # hand1 = leftmost hand, hand2 = rightmost hand.
            detected.sort(key=lambda points: float(points[0, 0]))

            # Missing hands are represented by zero features.
            slots = [
                detected[0] if len(detected) >= 1 else None,
                detected[1] if len(detected) >= 2 else None,
            ]

            features = []

            for hand in slots:
                if hand is None:
                    features.extend([0.0] * 63)
                else:
                    # Keep image-relative coordinates so the model
                    # can learn the spatial relationship between hands.
                    features.extend(hand.flatten().tolist())

            writer.writerow([
                label,
                str(path.relative_to(ROOT)),
                int(slots[0] is not None),
                int(slots[1] is not None),
                *features,
            ])

            successful += 1
            class_counts[label] = class_counts.get(label, 0) + 1

            if index % 200 == 0 or index == len(images):
                print(
                    f"\rProcessed {index}/{len(images)} | "
                    f"Saved: {successful} | Skipped: {skipped}",
                    end="",
                    flush=True,
                )

print("\n\n========== EXTRACTION SUMMARY ==========")
print("Total images:", len(images))
print("Successfully extracted:", successful)
print("Skipped (no hands):", skipped)
print("Errors:", errors)

print("\nHand detection counts:")
print("No hands:", hand_counts[0])
print("One hand:", hand_counts[1])
print("Two hands:", hand_counts[2])

print("\nImages per class:")
for label, count in sorted(class_counts.items()):
    print(f"{label}: {count}")

print("\nCSV saved to:", OUTPUT)
print("Features per image: 128")
