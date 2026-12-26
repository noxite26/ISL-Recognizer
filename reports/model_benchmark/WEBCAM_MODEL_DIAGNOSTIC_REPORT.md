# Webcam Model Diagnostic Audit Report

**Date:** 2026-12-24  
**Model Audited:** `output/benchmark_clean/random_forest_clean_benchmark.joblib`  
**Dataset:** `data/External_Alphabet/Training/` (RealSign Indian Sign Language Dataset)  
**Webcam Log Inspected:** `output/webcam_evaluation/webcam_eval_samples.csv`

---

## 1. Model & Feature Compatibility (Code Inspection)
- **Expected feature count:** `128` (`2` hands × `21` landmarks × `3` coordinates + `2` binary presence flags).
- **Parity between `scripts/benchmark_clean_model.py` and `scripts/webcam_evaluation.py`:**
  - **Hand ordering:** Left-to-right by wrist x-coordinate (`points[0, 0]`).
  - **Normalization:** Wrist-centered (midpoint of active wrists) and scaled by max L2 norm.
  - **Missing-hand handling:** Zeroed coordinates + `0.0` presence flag.
  - **Confirmed inconsistencies:** **None** in feature engineering. (Note: `webcam_evaluation.py` uses `RunningMode.VIDEO` while `benchmark_clean_model.py` uses `RunningMode.IMAGE`, and `cv2.flip(frame, 1)` is applied *only* to the display canvas, not to the inference frame.)

---

## 2. Webcam Evaluation CSV Analysis (Executed Inspection)
From `output/webcam_evaluation/webcam_eval_samples.csv` (**76 total rows**):
- **Overall accuracy:** `16 / 76` (**21.05%** raw and stabilized).
- **Detected-hand accuracy (`hands_detected > 0`):** `16 / 47` (**34.04%**).
- **Hand-detection distribution:**
  - `hands_detected == 0`: **29** (all predicted `NONE`, `conf = 0.0`).
  - `hands_detected == 1`: **29**
  - `hands_detected == 2`: **18**
- **Confidence:** Mean confidence on correct predictions = **0.451**; mean confidence on wrong predictions = **0.146** (range `0.139`–`0.594` on detected-hand errors).
- **Observed misclassifications:** Frequent collapse toward `M`, `P`, `Q`, `L`, `O` with low confidence (`0.14`–`0.47`), including `D -> Q (hands=2, conf=0.2146)`.

---

## 3. Offline Inference Reproduction
- **Status:** **Not executed** in this session because `/tmp/audit_venv` was cleared on server restart and system `python3` lacks `cv2`, `mediapipe`, `joblib`, and `pandas`.

---

## 4. Likely Causes of Low Webcam Accuracy (Ranked by Confidence)
1. **High Confidence — Domain Shift (Signer, Camera Angle, Background, Lighting):** The Random Forest was trained on RealSign images without signer-independent splitting (`dHash` grouping only isolates near-identical frames, not unseen signers/environments).
2. **High Confidence — Partial Hand Detection (`hands=1` on 2-hand signs):** `29 / 47` detected webcam samples only detected 1 hand, zeroing out the 2nd hand slot and pushing the sample out-of-distribution.
3. **Medium Confidence — Image vs. Video Mode & Tracking:** `RunningMode.VIDEO` with `min_tracking_confidence=0.3` can produce noisier landmarks under motion/blur than static `RunningMode.IMAGE` training data.

---

## 5. Recommended Next Steps
1. **Collect a small multi-signer / multi-background webcam validation set** (e.g., 5–10 samples per letter with `hands_detected == 2` verified).
2. **Evaluate with `min_hand_detection_confidence=0.5`** to reduce low-quality partial detections.
3. **Consider data augmentation** (mirroring, slight 3D rotation/jitter of normalized landmarks) or a **temporal/MLP/LSTM model** once clean multi-signer data is available.
