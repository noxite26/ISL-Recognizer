# Phase 3: Real-World Webcam Evaluation Report

**Date:** 2026-12-19  
**Model Evaluated:** `output/benchmark_clean/random_forest_clean_benchmark.joblib`  
**Evaluation Tool:** `scripts/webcam_evaluation.py`  
**Output Log:** `output/webcam_evaluation/webcam_eval_samples.csv`

---

## 1. Inference Parity Verification

Verified `scripts/live_test_two_hand.py` against `scripts/benchmark_clean_model.py`:
- **Hand ordering:** Left-to-right by wrist x-coordinate (`points[0, 0]`).
- **Normalization:** Wrist-centered (midpoint of active wrists) and scaled by max L2 norm.
- **Missing-hand handling:** Zeroed coordinates + 2 binary presence flags (`128` features total).
- **MediaPipe configuration:** `num_hands=2`, `min_hand_detection_confidence=0.3`, `min_hand_presence_confidence=0.3`.
- **macOS Webcam Backend:** `cv2.CAP_AVFOUNDATION` (640×480).

---

## 2. Investigation of the 274 Failed Test Detections

From `output/benchmark_clean/failed_detections.csv` (`split == "test"`):
- **Total test failures:** **274 / 3,728** (7.35% failure rate; 92.65% detection coverage).
- **Failure reason:** All **274** failures are `zero_hands_detected` (0 unreadable images).
- **Top failing classes:** `B` (**62**), `V` (**35**), `D` (**34**), `I` (**22**), `C` (**20**), `O` (**17**), `Z` (**16**).
- **Likely cause for `B` (62 failures):** Flat/edge-on palm orientations or overlapping two-hand configurations reduce MediaPipe's palm-detector confidence below `0.3`.

---

## 3. Reproducible Webcam Evaluation Protocol

Run the evaluation tool on your MacBook Air:
```bash
python scripts/webcam_evaluation.py --stabilize
```
1. Perform each ISL sign (`A`–`Z`) in front of the webcam.
2. Press the corresponding key (`A`–`Z`) to log `(timestamp, actual_label, raw_pred, raw_conf, stabilized_pred, hands_detected, fps, raw_correct, stabilized_correct)` to `output/webcam_evaluation/webcam_eval_samples.csv`.
3. Press `q` or `ESC` to finish.

---

## 4. Live Webcam Metrics (Pending Manual Collection)

*To be populated after running `scripts/webcam_evaluation.py --stabilize` on the MacBook Air:*
- **Webcam detection rate:** Pending
- **Raw classification accuracy:** Pending
- **Stabilized classification accuracy:** Pending
- **Average FPS / latency:** Pending
- **Observed limitations:** Pending
