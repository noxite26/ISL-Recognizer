from collections import Counter, deque
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import cv2
import joblib
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "output" / "benchmark_clean" / "random_forest_clean_benchmark.joblib"
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
REF_IMAGE_PATH = ROOT / "references" / "ISLRTC_English_Alphabet_ref.png"
DIAG_DIR = ROOT / "output" / "live_error_diagnostic"
DIAG_CSV = DIAG_DIR / "live_error_diagnostic_samples.csv"
DIAG_SNAPSHOTS = DIAG_DIR / "snapshots"
DIAG_LETTERS = ["D", "G", "H", "K", "M", "N", "P", "Q", "T", "V", "W", "Y"]
DIAG_EXPECTED_HANDS = {ch: (1 if ch == "V" else 2) for ch in DIAG_LETTERS}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def prepare_features(hand_landmarks):
    """Extract 128-d two-hand wrist-centered normalized features matching training."""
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
    points -= origin
    scale = np.linalg.norm(points[active], axis=2).max()
    if scale > 1e-8:
        points /= scale
    points[present == 0] = 0.0

    return np.concatenate([points.flatten(), present]).reshape(1, -1), int(present.sum())


class PredictionStabilizer:
    """Temporal smoothing over a rolling prediction history with no-hand clearing."""

    def __init__(
        self,
        history_size: int = 8,
        min_votes: int = 4,
        conf_threshold: float = 0.35,
        no_hand_clear_frames: int = 5,
    ):
        self.history = deque(maxlen=history_size)
        self.min_votes = min_votes
        self.conf_threshold = conf_threshold
        self.no_hand_clear_frames = no_hand_clear_frames
        self.no_hand_streak = 0
        self.current_letter = "--"
        self.current_conf = 0.0
        self.status = "No hands"

    def reset(self):
        self.history.clear()
        self.no_hand_streak = 0
        self.current_letter = "--"
        self.current_conf = 0.0
        self.status = "No hands"

    def update(self, hands_detected: int, raw_pred: str = "NONE", raw_conf: float = 0.0):
        if hands_detected == 0:
            self.no_hand_streak += 1
            if self.no_hand_streak >= self.no_hand_clear_frames:
                self.history.clear()
                self.current_letter = "--"
                self.current_conf = 0.0
            self.status = "No hands"
            return self.current_letter, self.current_conf, self.status

        self.no_hand_streak = 0
        if raw_conf >= self.conf_threshold and raw_pred != "NONE":
            self.history.append((raw_pred, raw_conf))
        else:
            self.history.append(("UNCERTAIN", raw_conf))

        valid = [(lbl, c) for lbl, c in self.history if lbl != "UNCERTAIN"]
        if not valid:
            self.current_letter = "--"
            self.current_conf = raw_conf
            self.status = "Uncertain"
            return self.current_letter, self.current_conf, self.status

        top_label, count = Counter(lbl for lbl, _ in valid).most_common(1)[0]
        mean_conf = float(np.mean([c for lbl, c in valid if lbl == top_label]))

        if count >= self.min_votes:
            self.current_letter = top_label
            self.current_conf = mean_conf
            self.status = "Recognising"
        else:
            self.status = "Stabilising"
            self.current_conf = mean_conf

        return self.current_letter, self.current_conf, self.status


class CameraController:
    """Manages webcam start/stop lifecycle."""

    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self.cap = None
        self.running = False

    def start(self) -> bool:
        if self.running and self.cap is not None and self.cap.isOpened():
            return True
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap = cap
        self.running = True
        return True

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def read(self):
        if not self.running or self.cap is None:
            return False, None
        return self.cap.read()


def get_top_k_predictions(classes, probs, k: int = 3):
    order = np.argsort(probs)[::-1][:k]
    top_labels = [str(classes[i]) for i in order]
    top_probs = [float(probs[i]) for i in order]
    return top_labels[0], top_probs[0], top_labels, top_probs


class LiveErrorDiagnostic:
    """Tracks 10 valid captures per problematic letter without discarding unexpected hand counts."""

    def __init__(self, target_per_letter: int = 10):
        self.letters = DIAG_LETTERS
        self.expected_hands_map = DIAG_EXPECTED_HANDS
        self.target = target_per_letter
        self.idx = 0
        self.counts = {ch: 0 for ch in self.letters}

    @property
    def is_complete(self) -> bool:
        return self.idx >= len(self.letters)

    @property
    def current_letter(self):
        return None if self.is_complete else self.letters[self.idx]

    @property
    def expected_hands(self) -> int:
        ch = self.current_letter
        return self.expected_hands_map[ch] if ch else 0

    def record_capture(self, hands_detected: int) -> bool:
        """Returns True if unexpected hand count (recorded but does not advance valid count)."""
        if self.is_complete:
            return False
        unexpected = hands_detected != self.expected_hands
        if not unexpected:
            ch = self.current_letter
            self.counts[ch] += 1
            if self.counts[ch] >= self.target:
                self.idx += 1
        return unexpected

    def progress_text(self) -> str:
        if self.is_complete:
            total = sum(self.counts.values())
            return f"COMPLETE ({total}/{len(self.letters) * self.target})"
        ch = self.current_letter
        return f"{ch}: {self.counts[ch]}/{self.target} (Exp {self.expected_hands}h)"


def draw_landmarks(frame, hand_landmarks):
    h, w = frame.shape[:2]
    for hand in hand_landmarks:
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 220, 0), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 3, (0, 120, 255), -1)


STATUS_COLORS = {
    "Recognising": (0, 220, 0),
    "Stabilising": (0, 190, 255),
    "Uncertain": (0, 140, 255),
    "No hands": (0, 0, 255),
    "Camera Paused": (180, 180, 180),
}


def main():
    parser = argparse.ArgumentParser(description="Continuous Real-Time ISL Alphabet Recognizer")
    parser.add_argument("--history-size", type=int, default=8, help="Rolling prediction buffer size")
    parser.add_argument("--min-votes", type=int, default=4, help="Minimum votes in history to confirm a letter")
    parser.add_argument("--conf-threshold", type=float, default=0.35, help="Minimum classifier probability per frame")
    parser.add_argument("--no-hand-clear", type=int, default=5, help="Frames with 0 hands before clearing last letter")
    parser.add_argument("--diagnostic", action="store_true", help="Run 12-letter diagnostic capture mode (10 valid/letter)")
    args = parser.parse_args()

    classifier = joblib.load(MODEL_PATH)
    diag = LiveErrorDiagnostic(target_per_letter=10) if args.diagnostic else None
    diag_file = None
    diag_writer = None
    if args.diagnostic:
        DIAG_SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        write_hdr = not DIAG_CSV.exists()
        diag_file = DIAG_CSV.open("a", newline="")
        diag_writer = csv.writer(diag_file)
        if write_hdr:
            diag_writer.writerow([
                "timestamp", "actual_label", "hands_detected", "expected_hands", "unexpected_hand_flag",
                "raw_pred", "raw_conf", "top1_pred", "top1_prob", "top2_pred", "top2_prob", "top3_pred", "top3_prob",
                "snapshot_file", *[f"f{i}" for i in range(128)],
            ])
    stabilizer = PredictionStabilizer(
        history_size=args.history_size,
        min_votes=args.min_votes,
        conf_threshold=args.conf_threshold,
        no_hand_clear_frames=args.no_hand_clear,
    )
    cam = CameraController(640, 480)
    if not cam.start():
        raise SystemExit("Camera unavailable. Check macOS Camera permissions.")

    ref_img = cv2.imread(str(REF_IMAGE_PATH)) if REF_IMAGE_PATH.is_file() else None
    show_ref = False

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    prev_t = time.monotonic()
    fps = 0.0
    start_t = time.monotonic()

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                loop_start = time.monotonic()
                dt = loop_start - prev_t
                prev_t = loop_start
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

                hands_detected = 0
                raw_pred = "NONE"
                raw_conf = 0.0
                top_labels = ["NONE", "NONE", "NONE"]
                top_probs = [0.0, 0.0, 0.0]
                feats = None
                frame_raw = None

                if cam.running:
                    ok, frame = cam.read()
                    if not ok or frame is None:
                        break
                    frame_raw = frame.copy()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                    ts_ms = int((loop_start - start_t) * 1000)
                    res = detector.detect_for_video(mp_img, ts_ms)

                    if res.hand_landmarks:
                        draw_landmarks(frame, res.hand_landmarks)
                        feats, hands_detected = prepare_features(res.hand_landmarks)
                        if feats is not None:
                            probs = classifier.predict_proba(feats)[0]
                            raw_pred, raw_conf, top_labels, top_probs = get_top_k_predictions(classifier.classes_, probs, k=3)

                    if diag:
                        letter, conf, status = raw_pred, raw_conf, f"Diag: {diag.progress_text()}"
                    else:
                        letter, conf, status = stabilizer.update(hands_detected, raw_pred, raw_conf)
                    display = cv2.flip(frame, 1)
                else:
                    display = np.zeros((480, 640, 3), dtype=np.uint8)
                    letter, conf, status = "--", 0.0, "Camera Paused"

                proc_ms = (time.monotonic() - loop_start) * 1000.0
                color = STATUS_COLORS.get(status, (255, 255, 255))

                cv2.rectangle(display, (10, 10), (260, 130), (20, 20, 20), -1)
                cv2.putText(display, letter, (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.6, color, 4)
                cv2.putText(display, f"{status}", (125, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(display, f"Conf: {conf:.2f}", (125, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
                cv2.putText(display, f"Hands: {hands_detected}", (125, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)

                cv2.putText(display, f"FPS: {fps:.1f} | {proc_ms:.1f} ms | RUNNING", (15, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(display, "S: Start/Stop Camera | R: ISLRTC Ref | C: Clear | Q/ESC: Quit", (15, 468), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                cv2.imshow("ISL Recognizer (Continuous)", display)

                if show_ref and ref_img is not None:
                    cv2.imshow("ISLRTC ISL Alphabet Reference", ref_img)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("s"), ord("S")):
                    if cam.running:
                        cam.stop()
                        stabilizer.reset()
                    else:
                        cam.start()
                elif key in (ord("c"), ord("C")):
                    stabilizer.reset()
                elif key in (32, 13) and diag and not diag.is_complete and frame_raw is not None:
                    ts_now = datetime.now().isoformat(timespec="seconds")
                    gt = diag.current_letter
                    exp_h = diag.expected_hands
                    unexpected = diag.record_capture(hands_detected)
                    snap_name = f"{ts_now.replace(':', '-')}_{gt}_{'unexp' if unexpected else 'ok'}.jpg"
                    cv2.imwrite(str(DIAG_SNAPSHOTS / snap_name), frame_raw)
                    feat_vals = [float(x) for x in feats.flatten()] if feats is not None else [0.0] * 128
                    diag_writer.writerow([
                        ts_now, gt, hands_detected, exp_h, int(unexpected),
                        raw_pred, round(raw_conf, 4),
                        top_labels[0], round(top_probs[0], 4),
                        top_labels[1], round(top_probs[1], 4),
                        top_labels[2], round(top_probs[2], 4),
                        snap_name, *feat_vals,
                    ])
                    diag_file.flush()
                    print(f"Diag recorded: GT={gt} | Hands={hands_detected}/{exp_h} | Top3={list(zip(top_labels, [round(p,3) for p in top_probs]))}")
                elif key in (ord("r"), ord("R")):
                    show_ref = not show_ref
                    if not show_ref:
                        try:
                            cv2.destroyWindow("ISLRTC ISL Alphabet Reference")
                        except cv2.error:
                            pass
    finally:
        if diag_file is not None:
            diag_file.close()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
