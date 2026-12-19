from pathlib import Path
import time
import cv2
import joblib
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "output/model/random_forest_two_hand.joblib"
HAND_MODEL = ROOT / "models/hand_landmarker.task"

classifier = joblib.load(MODEL_PATH)

if classifier.n_features_in_ != 128:
    raise SystemExit("Expected a model with 128 features.")

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(HAND_MODEL)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)

def prepare_features(hand_landmarks):
    detected = []

    for hand in hand_landmarks:
        points = np.array(
            [[p.x, p.y, p.z] for p in hand],
            dtype=np.float32,
        )
        detected.append(points)

    # Same left-to-right ordering used during training.
    detected.sort(key=lambda points: float(points[0, 0]))

    points = np.zeros((2, 21, 3), dtype=np.float32)
    present = np.zeros(2, dtype=np.float32)

    for i, hand in enumerate(detected[:2]):
        points[i] = hand
        present[i] = 1.0

    active = np.flatnonzero(present > 0)

    if len(active) == 0:
        return None

    origin = points[active, 0, :].mean(axis=0)
    points -= origin

    scale = np.linalg.norm(points[active], axis=2).max()

    if scale > 1e-8:
        points /= scale

    points[present == 0] = 0

    return np.concatenate([
        points.flatten(),
        present
    ]).reshape(1, -1)

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    raise SystemExit("Camera unavailable. Check macOS permissions.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

previous_time = time.monotonic()
fps = 0.0

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = camera.read()

            if not ok:
                break

            # Do not mirror the input before inference.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )

            timestamp = time.monotonic_ns() // 1_000_000
            result = detector.detect_for_video(mp_image, timestamp)

            hand_count = len(result.hand_landmarks)
            label = "No hand detected"
            confidence = 0.0

            h, w = frame.shape[:2]

            if hand_count:
                features = prepare_features(result.hand_landmarks)

                probabilities = classifier.predict_proba(features)[0]
                best = int(np.argmax(probabilities))

                label = str(classifier.classes_[best])
                confidence = float(probabilities[best])

                connections = (
                    mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
                )

                for hand in result.hand_landmarks:
                    for connection in connections:
                        start = hand[connection.start]
                        end = hand[connection.end]

                        p1 = (int(start.x * w), int(start.y * h))
                        p2 = (int(end.x * w), int(end.y * h))

                        cv2.line(frame, p1, p2, (0, 255, 0), 2)

                    for point in hand:
                        center = (int(point.x * w), int(point.y * h))
                        cv2.circle(frame, center, 4, (0, 150, 255), -1)

            now = time.monotonic()
            instant_fps = 1.0 / max(now - previous_time, 1e-6)
            fps = instant_fps if fps == 0 else 0.85 * fps + 0.15 * instant_fps
            previous_time = now

            cv2.rectangle(frame, (0, 0), (w, 90), (25, 25, 25), -1)

            cv2.putText(
                frame,
                f"Sign: {label} | Hands: {hand_count}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.1%} | FPS: {fps:.1f}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 255, 200),
                1,
            )

            cv2.putText(
                frame,
                "Press Q or ESC to quit",
                (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow("ISL Two-Hand Model Test", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()
