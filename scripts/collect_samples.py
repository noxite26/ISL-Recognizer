
from pathlib import Path
import sys
import time
import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ISLRTC_Collected"

if len(sys.argv) != 2:
    raise SystemExit("Usage: python scripts/collect_samples.py K")

label = sys.argv[1].upper()

if len(label) != 1 or not label.isalpha():
    raise SystemExit("Enter one letter from A to Z.")

SAVE_DIR = DATA_DIR / label
SAVE_DIR.mkdir(parents=True, exist_ok=True)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(ROOT / "models" / "hand_landmarker.task")
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    raise SystemExit(
        "Camera unavailable. Check macOS camera permissions."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

existing = len(list(SAVE_DIR.glob("*.jpg")))
saved = existing

print(f"Collecting letter {label}")
print("SPACE = save image | Q = finish")
print(f"Existing images: {existing}")

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read camera frame.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000
            result = detector.detect_for_video(mp_image, timestamp_ms)
            hand_count = len(result.hand_landmarks)

            display = frame.copy()
            h, w = display.shape[:2]

            connections = (
                mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
            )

            for hand in result.hand_landmarks:
                for connection in connections:
                    start = hand[connection.start]
                    end = hand[connection.end]

                    p1 = (int(start.x * w), int(start.y * h))
                    p2 = (int(end.x * w), int(end.y * h))

                    cv2.line(display, p1, p2, (0, 255, 0), 2)

                for point in hand:
                    center = (int(point.x * w), int(point.y * h))
                    cv2.circle(display, center, 4, (0, 150, 255), -1)

            cv2.rectangle(display, (0, 0), (w, 85), (25, 25, 25), -1)

            cv2.putText(
                display,
                f"LETTER: {label} | HANDS: {hand_count}",
                (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"SAVED: {saved} | SPACE = SAVE | Q = FINISH",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 255, 200),
                1,
            )

            cv2.imshow("ISL Training Data Collection", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord(" "):
                if hand_count == 0:
                    print("No hand detected. Image not saved.")
                    continue

                saved += 1
                filename = SAVE_DIR / f"{label}_{saved:04d}.jpg"

                if cv2.imwrite(str(filename), frame):
                    print(f"Saved {filename.name} ({hand_count} hands)")
                else:
                    saved -= 1
                    print("Could not save image.")

finally:
    camera.release()
    cv2.destroyAllWindows()

print(f"\nFinished collecting {label}.")
print(f"Total images in folder: {saved}")
print(f"Saved in: {SAVE_DIR}")

