# Controlled D vs Q Misclassification Investigation

**Date:** 2026-12-25  
**Scope:** Read-only investigation of `output/webcam_evaluation/controlled_5letter_eval.csv` alongside `reports/model_benchmark/D_Q_INVESTIGATION.md` and `references/ISLRTC_English_Alphabet_ref.png`.

---

## 1. Controlled 5-Letter Experiment Results (`controlled_5letter_eval.csv`, n = 56)
- **`B`:** `10/10` (100%), confidence `0.4252`–`0.7406`
- **`C`:** `10/10` (100%), confidence `0.6003`–`0.7537`
- **`E`:** `10/10` (100%), confidence `0.2733`–`0.3437`
- **`A`:** `10/16` (62.5%), confidence `0.1563`–`0.6017`
- **`D`:** **`0/10` (0%)** — all 10 samples predicted **`Q`**, confidence **`0.1451`–`0.1738`**.

---

## 2. Offline Replay & Feature Availability
- `controlled_5letter_eval.csv` logs only `timestamp, actual_label, raw_pred, raw_conf, stabilized_pred, hands_detected, fps, raw_correct, stabilized_correct`.
- **Raw webcam 128-d landmark vectors and video frames are not saved** in the CSV, so exact offline replay on the 10 controlled `D` samples is **unavailable**.

---

## 3. Comparison with Offline `D_Q_INVESTIGATION.md` & ISLRTC Reference
- **Offline Benchmark (`output/benchmark_clean/confusion_matrix.csv`):** `D` (`120/121`) and `Q` (`142/142`) had **0 D/Q confusions** and well-separated mean 128-d vectors (L2 distance = `4.1718`).
- **ISLRTC Reference (`references/ISLRTC_English_Alphabet_ref.png`):**
  - **`D`**: One hand forms a vertical index-thumb loop/ring while the other hand's index finger touches/joins it.
  - **`Q`**: One hand forms a ring/loop while the other hand's index finger hooks/points into it from the side.
  - Visually, `D` and `Q` share a very similar two-hand "index finger + ring/loop" geometry.

---

## 4. Ranked Causes & Recommended Next Experiment

1. **High Confidence — Sign Execution / Orientation & Camera-Angle Shift:** Because `D` and `Q` share a similar two-hand loop+index geometry in ISLRTC, a slight rotation or wrist-angle difference in front of the webcam shifts the 128-d normalized coordinates into `Q`'s Random Forest region, explaining the **very low confidence (`0.145`–`0.174`)** (near-uniform tree voting).
2. **Medium Confidence — Mirrored Preview Disorientation:** The mirrored preview (`cv2.flip`) can cause a signer to mirror asymmetric `D`/`Q` hand roles relative to the unmirrored inference frame.
3. **Low Confidence — Dataset Label Overlap:** Unlikely given `0` offline D/Q confusions.

**Smallest Next Experiment:** Temporarily log the 128-d landmark vector (or a snapshot image) during `D` and `Q` captures in a separate diagnostic run to inspect whether the webcam `D` landmarks cluster near `Q` in training space or are out-of-distribution.
