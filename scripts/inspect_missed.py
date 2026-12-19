from pathlib import Path
import csv
import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "ISL_Dataset"
MODEL = ROOT / "models" / "hand_landmarker.task"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
images = sorted(
    p for p in DATASET.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
)

missed = []

with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    for i, path in enumerate(images, 1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb)
        )

        result = detector.detect(image)

        if not result.hand_landmarks:
            missed.append(path)

        if i % 100 == 0:
            print(f"Checked {i}/{len(images)}")

csv_path = OUT / "missed_images.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["label", "path"])
    for p in missed:
        writer.writerow([
            p.relative_to(DATASET).parts[0],
            str(p.relative_to(ROOT))
        ])

# Make a contact sheet with 5 columns.
cell_w, cell_h = 200, 230
columns = 5
rows = (len(missed) + columns - 1) // columns

if rows:
    sheet = np.full(
        (rows * cell_h, columns * cell_w, 3),
        245, dtype=np.uint8
    )

    for i, path in enumerate(missed):
        image = cv2.imread(str(path))
        if image is None:
            continue

        h, w = image.shape[:2]
        scale = min(180 / w, 180 / h)
        resized = cv2.resize(
            image, (int(w * scale), int(h * scale))
        )

        x = (i % columns) * cell_w
        y = (i // columns) * cell_h

        rh, rw = resized.shape[:2]
        sheet[y:y+rh, x:x+rw] = resized

        label = path.relative_to(DATASET).parts[0]
        cv2.putText(
            sheet, f"{label}: {path.name[:18]}",
            (x, y + 205),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            (20, 20, 20), 1, cv2.LINE_AA
        )

    sheet_path = OUT / "missed_contact_sheet.jpg"
    cv2.imwrite(str(sheet_path), sheet)
    print(f"Contact sheet: {sheet_path}")

print(f"Missed images: {len(missed)}")
print(f"Image list: {csv_path}")
