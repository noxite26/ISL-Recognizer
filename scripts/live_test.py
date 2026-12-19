
from pathlib import Path
import time
import cv2
import joblib
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "output" / "model" / "random_forest.joblib"
HAND_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"

if not MODEL_PATH.exists():
    raise SystemExit(f"Classifier not found: {MODEL_PATH}")
if not HAND_MODEL_PATH.exists():
    raise SystemExit(f"MediaPipe model not found: {HAND_MODEL_PATH}")

classifier = joblib.load(MODEL_PATH)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)

def extract_features(hand_landmarks):
    points = np.array(
        [[p.x, p.y, p.z] for p in hand_landmarks],
        dtype=np.float32,
    )
    points -= points[0].copy()
    scale = np.linalg.norm(points, axis=1).max()
    if scale > 1e-8:
        points /= scale
    return points.flatten().reshape(1, -1)

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not camera.isOpened():
    camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)
if not camera.isOpened():
    raise SystemExit(
        "Could not open webcam. Check macOS camera permissions."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

previous_time = time.monotonic()
fps = 0.0

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a camera frame.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000
            result = detector.detect_for_video(mp_image, timestamp_ms)

            hand_count = len(result.hand_landmarks)
            label = "No hand detected"
            confidence = 0.0
            h, w = frame.shape[:2]

            # Draw every detected hand.
            if hand_count:
                for hand_index, hand in enumerate(result.hand_landmarks):
                    print(
                        f"\rHands detected: {hand_count}",
                        end="",
                        flush=True,
                    )

                    connections = (
                        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
                    )

                    for connection in connections:
                        start = hand[connection.start]
                        end = hand[connection.end]
                        p1 = (int(start.x * w), int(start.y * h))
                        p2 = (int(end.x * w), int(end.y * h))
                        cv2.line(frame, p1, p2, (0, 255, 0), 2)

                    for point in hand:
                        center = (int(point.x * w), int(point.y * h))
                        cv2.circle(frame, center, 4, (0, 150, 255), -1)

                # The current classifier still predicts from one hand only.
                # This is for detector testing, not two-hand sign recognition.
                features = extract_features(result.hand_landmarks[0])
                probabilities = classifier.predict_proba(features)[0]
                best_index = int(np.argmax(probabilities))
                label = str(classifier.classes_[best_index])
                confidence = float(probabilities[best_index])

            now = time.monotonic()
            instant_fps = 1.0 / max(now - previous_time, 1e-6)
            fps = instant_fps if fps == 0 else 0.85 * fps + 0.15 * instant_fps
            previous_time = now

            cv2.rectangle(frame, (0, 0), (w, 85), (25, 25, 25), -1)
            cv2.putText(
                frame, f"Hands detected: {hand_count} | Sign: {label}",
                (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2,
            )
            cv2.putText(
                frame, f"Model score: {confidence:.0%}   FPS: {fps:.1f}",
                (15, 65), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 255, 200), 1,
            )
            cv2.putText(
                frame, "Press Q or ESC to quit",
                (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1,
            )

            cv2.imshow("ISL - Live Random Forest Test", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
finally:
    camera.release()
    cv2.destroyAllWindows()
