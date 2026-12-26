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
OUT_CSV = ROOT / "output" / "webcam_evaluation" / "webcam_eval_samples.csv"
CONTROLLED_CSV = ROOT / "output" / "webcam_evaluation" / "controlled_5letter_eval.csv"
DQ_DIAG_DIR = ROOT / "output" / "dq_diagnostic"
DQ_DIAG_CSV = DQ_DIAG_DIR / "dq_diagnostic_samples.csv"
DQ_SNAPSHOTS_DIR = DQ_DIAG_DIR / "snapshots"
CONTROLLED_LETTERS = ["A", "B", "C", "D", "E"]
EXPECTED_HANDS = {"A": 2, "B": 2, "C": 1, "D": 2, "E": 2}

LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def prepare_features(hand_landmarks):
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


class CountdownCapture:
    def __init__(self, duration: float = 3.0):
        self.duration = duration
        self.active = False
        self.start_time = 0.0

    def start(self, now: float) -> bool:
        if self.active:
            return False
        self.active = True
        self.start_time = now
        return True

    def cancel(self) -> bool:
        if not self.active:
            return False
        self.active = False
        return True

    def remaining(self, now: float) -> float:
        if not self.active:
            return 0.0
        return max(0.0, self.duration - (now - self.start_time))

    def update(self, now: float) -> bool:
        if not self.active:
            return False
        if (now - self.start_time) >= self.duration:
            self.active = False
            return True
        return False


class ControlledExperiment:
    def __init__(self, target_per_letter: int = 10):
        self.letters = CONTROLLED_LETTERS
        self.expected_hands_map = EXPECTED_HANDS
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

    def can_start(self, hands_detected: int) -> bool:
        return (not self.is_complete) and (hands_detected == self.expected_hands)

    def record_sample(self):
        if self.is_complete:
            return
        ch = self.current_letter
        self.counts[ch] += 1
        if self.counts[ch] >= self.target:
            self.idx += 1

    def progress_text(self) -> str:
        if self.is_complete:
            total = sum(self.counts.values())
            return f"COMPLETE ({total}/{len(self.letters) * self.target})"
        ch = self.current_letter
        return f"{ch}: {self.counts[ch]}/{self.target} (Need {self.expected_hands}h)"


class DQDiagnosticExperiment(ControlledExperiment):
    def __init__(self, target_per_letter: int = 10):
        super().__init__(target_per_letter=target_per_letter)
        self.letters = ["D", "Q"]
        self.expected_hands_map = {"D": 2, "Q": 2}
        self.counts = {ch: 0 for ch in self.letters}


def write_dq_diagnostic_row(writer, frame, snapshot_dir: Path, ts: str, gt_letter: str, raw_pred: str, raw_conf: float, hands_detected: int, feats):
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    ts_safe = ts.replace(":", "-")
    snap_path = snapshot_dir / f"{ts_safe}_{gt_letter}.jpg"
    cv2.imwrite(str(snap_path), frame)
    feat_vals = [float(x) for x in feats.flatten()] if feats is not None else [0.0] * 128
    writer.writerow([ts, gt_letter, raw_pred, round(raw_conf, 4), hands_detected, snap_path.name, *feat_vals])


def get_readiness_status(hands_detected: int, stabilize: bool, is_stable: bool):
    if hands_detected == 0:
        return "NO HANDS DETECTED - WILL LOG AS FAILED", (0, 0, 255)
    if not stabilize:
        return "READY", (0, 220, 0)
    if is_stable:
        return "STABLE", (0, 220, 0)
    return "STABILIZING...", (0, 190, 255)


def draw_landmarks(frame, hand_landmarks):
    h, w = frame.shape[:2]
    for hand in hand_landmarks:
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 220, 0), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 3, (0, 120, 255), -1)


def draw_selector_bar(canvas, selected_idx):
    # 2 rows of 13 buttons at the bottom of the 640x560 canvas (y=480..560)
    btn_w = 640 // 13
    btn_h = 36
    boxes = []
    for i, ch in enumerate(LETTERS):
        row = i // 13
        col = i % 13
        x1 = col * btn_w + 2
        y1 = 484 + row * (btn_h + 2)
        x2 = x1 + btn_w - 4
        y2 = y1 + btn_h - 2
        color = (0, 180, 255) if i == selected_idx else (60, 60, 60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
        cv2.putText(canvas, ch, (x1 + 14, y1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        boxes.append((i, x1, y1, x2, y2))
    return boxes


def main():
    parser = argparse.ArgumentParser(description="Two-hand-only ISL webcam evaluation tool")
    parser.add_argument("--stabilize", action="store_true", help="Enable rolling-buffer stabilized predictions")
    parser.add_argument("--buffer-size", type=int, default=10, help="Rolling buffer size")
    parser.add_argument("--conf-threshold", type=float, default=0.60, help="Minimum confidence for stabilized prediction")
    parser.add_argument("--min-duration", type=float, default=0.40, help="Minimum stable duration (seconds)")
    parser.add_argument("--controlled", action="store_true", help="Run controlled 5-letter (A-E, 10/letter) diagnostic mode")
    parser.add_argument("--dq-diagnostic", action="store_true", help="Run D vs Q diagnostic capture (10/letter, saves 128 features + frame)")
    args = parser.parse_args()

    if args.controlled and args.dq_diagnostic:
        raise SystemExit("Use --controlled OR --dq-diagnostic, not both.")

    classifier = joblib.load(MODEL_PATH)
    if args.dq_diagnostic:
        active_csv = DQ_DIAG_CSV
        DQ_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        exp = DQDiagnosticExperiment(target_per_letter=10)
    elif args.controlled:
        active_csv = CONTROLLED_CSV
        exp = ControlledExperiment(target_per_letter=10)
    else:
        active_csv = OUT_CSV
        exp = None
    active_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not active_csv.exists()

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

    cam = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cam.isOpened():
        cam = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)
    if not cam.isOpened():
        raise SystemExit("Camera unavailable. Check macOS Camera permissions.")

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    state = {"selected_idx": 0, "boxes": []}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for idx, x1, y1, x2, y2 in state["boxes"]:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    state["selected_idx"] = idx
                    break

    cv2.namedWindow("ISL Webcam Evaluation")
    cv2.setMouseCallback("ISL Webcam Evaluation", on_mouse)

    pred_buffer = deque(maxlen=args.buffer_size)
    candidate_label = None
    candidate_start = 0.0
    stabilized_label = "NONE"
    countdown = CountdownCapture(duration=3.0)
    confirm_text = ""
    confirm_until = 0.0

    prev_t = time.monotonic()
    fps = 0.0
    start_t = time.monotonic()

    with active_csv.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            if args.dq_diagnostic:
                writer.writerow(["timestamp", "actual_label", "raw_pred", "raw_conf", "hands_detected", "snapshot_file", *[f"f{i}" for i in range(128)]])
            else:
                writer.writerow([
                    "timestamp", "actual_label", "raw_pred", "raw_conf",
                    "stabilized_pred", "hands_detected", "fps",
                    "raw_correct", "stabilized_correct",
                ])

        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cam.read()
                if not ok:
                    break

                now = time.monotonic()
                dt = now - prev_t
                prev_t = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                ts_ms = int((now - start_t) * 1000)
                res = detector.detect_for_video(mp_img, ts_ms)

                raw_pred = "NONE"
                raw_conf = 0.0
                hands_detected = 0
                feats = None

                if res.hand_landmarks:
                    draw_landmarks(frame, res.hand_landmarks)
                    feats, hands_detected = prepare_features(res.hand_landmarks)
                    if feats is not None:
                        probs = classifier.predict_proba(feats)[0]
                        idx = int(np.argmax(probs))
                        raw_pred = str(classifier.classes_[idx])
                        raw_conf = float(probs[idx])
                        if raw_conf >= args.conf_threshold:
                            pred_buffer.append(raw_pred)
                else:
                    pred_buffer.clear()

                is_stable = False
                if args.stabilize and len(pred_buffer) > 0:
                    top_label, _ = Counter(pred_buffer).most_common(1)[0]
                    if top_label != candidate_label:
                        candidate_label = top_label
                        candidate_start = now
                    elif (now - candidate_start) >= args.min_duration:
                        stabilized_label = top_label
                        is_stable = True
                else:
                    stabilized_label = raw_pred

                display_cam = cv2.flip(frame, 1)
                canvas = np.zeros((565, 640, 3), dtype=np.uint8)
                canvas[:480, :640] = display_cam

                gt_letter = exp.current_letter if (exp and not exp.is_complete) else LETTERS[state["selected_idx"]]
                if countdown.update(now):
                    ts_now = datetime.now().isoformat(timespec="seconds")
                    if args.dq_diagnostic:
                        write_dq_diagnostic_row(writer, frame, DQ_SNAPSHOTS_DIR, ts_now, gt_letter, raw_pred, raw_conf, hands_detected, feats)
                    else:
                        writer.writerow([
                            ts_now,
                            gt_letter,
                            raw_pred,
                            round(raw_conf, 4),
                            stabilized_label,
                            hands_detected,
                            round(fps, 1),
                            int(gt_letter == raw_pred),
                            int(gt_letter == stabilized_label),
                        ])
                    f.flush()
                    if exp:
                        exp.record_sample()
                        confirm_text = "EXPERIMENT COMPLETE!" if exp.is_complete else f"CAPTURED {gt_letter}!"
                    else:
                        confirm_text = f"CAPTURED {gt_letter}!"
                    confirm_until = now + 1.5
                    print(f"Recorded: GT={gt_letter} | Raw={raw_pred} ({raw_conf:.2f}) | Stab={stabilized_label} | Hands={hands_detected}")

                if args.dq_diagnostic:
                    cv2.putText(canvas, f"DQ Diag: {exp.progress_text()} | Ref: R", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 200, 255), 2)
                elif exp:
                    cv2.putText(canvas, f"Controlled: {exp.progress_text()}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                else:
                    cv2.putText(canvas, f"Selected GT: {gt_letter}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)

                status_text, status_color = get_readiness_status(hands_detected, args.stabilize, is_stable)
                cv2.putText(canvas, status_text, (15, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.72, status_color, 2)

                if hands_detected > 0:
                    cv2.putText(canvas, f"Raw Pred: {raw_pred} ({raw_conf:.2f})", (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    if args.stabilize:
                        cv2.putText(canvas, f"Stab Pred: {stabilized_label}", (15, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 0), 2)

                if countdown.active:
                    rem = int(np.ceil(countdown.remaining(now)))
                    cv2.putText(canvas, f"CAPTURING IN {rem}...", (150, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 215, 255), 3)
                elif now < confirm_until:
                    cv2.putText(canvas, confirm_text, (190, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                cv2.putText(canvas, f"Two-Hand Mode | Hands: {hands_detected} | FPS: {fps:.1f}", (15, 448), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(canvas, "SPACE/ENTER: 3s Capture | ESC: Cancel/Quit | A-Z or [/] | R: Ref | Q: Quit", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 200), 1)
                state["boxes"] = draw_selector_bar(canvas, state["selected_idx"])
                cv2.imshow("ISL Webcam Evaluation", canvas)

                if show_ref and ref_img is not None:
                    cv2.imshow("ISLRTC ISL Alphabet Reference", ref_img)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    if not countdown.cancel():
                        break
                elif key in (ord("q"), ord("Q")):
                    break
                elif key == ord("[") and not countdown.active:
                    state["selected_idx"] = (state["selected_idx"] - 1) % 26
                elif key == ord("]") and not countdown.active:
                    state["selected_idx"] = (state["selected_idx"] + 1) % 26
                elif key in (ord("r"), ord("R")):
                    show_ref = not show_ref
                    if not show_ref:
                        try:
                            cv2.destroyWindow("ISLRTC ISL Alphabet Reference")
                        except cv2.error:
                            pass
                elif key in (32, 13):  # SPACE or ENTER starts 3s countdown
                    if exp:
                        if exp.is_complete:
                            confirm_text = "EXPERIMENT COMPLETE!"
                            confirm_until = now + 1.5
                        elif not exp.can_start(hands_detected):
                            confirm_text = f"NEED {exp.expected_hands} HAND(S)!"
                            confirm_until = now + 1.5
                        else:
                            countdown.start(now)
                    else:
                        countdown.start(now)

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
