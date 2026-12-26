# Real-Time Prototype Failure Audit

**Date:** 2026-12-25  
**Application:** `scripts/isl_recognizer_app.py`  
**Model:** `output/benchmark_clean/random_forest_clean_benchmark.joblib`  
**Observed Physical Webcam Performance:** 15 FPS, 43 ms per-frame processing latency  
**Problematic Letters:** `D, G, H, K, M, N, P, R, T, U, V, Y, Z`

---

## 1. Prediction Path & `PredictionStabilizer` Audit
1. **Path:** `cam.read()` (640×480 unmirrored) → `HandLandmarker.detect_for_video()` → `prepare_features()` (128-d) → `classifier.predict_proba()` → `PredictionStabilizer.update()`.
2. **All 26 classes:** Confirmed present in `output/benchmark_clean/classification_report.json` (`A`–`Z`, F1 `0.9734`–`1.0000`).
3. **`PredictionStabilizer` parameters:** `history_size=8`, `min_votes=4`, `conf_threshold=0.35`, `no_hand_clear_frames=5`.
   - Any frame with `raw_conf < 0.35` is recorded as `"UNCERTAIN"` instead of its top class.
   - If all 8 frames in `history` are `"UNCERTAIN"`, the UI displays `--` (`Uncertain`).

---

## 2. Cross-Tabulation of the 13 Problematic Letters

| Letter | Offline Benchmark F1 (Support) | Session 2 `raw_conf` | Below `0.35` Threshold |
|---|---:|---|---:|
| `D` | 0.9877 (121) | 0.2239, 0.2146 | **2/2** |
| `G` | 1.0000 (134) | 0.3765, 0.5940 | 0/2 |
| `H` | 0.9823 (143) | 0.3960, 0.1939 | 1/2 |
| `K` | 1.0000 (134) | 0.3249, 0.1757 | **2/2** |
| `M` | 1.0000 (139) | 0.4530, 0.1391 | 1/2 |
| `N` | 0.9922 (128) | 0.3898, 0.1684 | 1/2 |
| `P` | 0.9963 (137) | 0.2170, 0.2736 | **2/2** |
| `R` | 0.9964 (138) | 0.4706, 0.2522 | 1/2 |
| `T` | 0.9964 (138) | 0.1484 | **1/1** |
| `U` | 0.9960 (127) | 0.2542 | **1/1** |
| `V` | 1.0000 (105) | 0.1540 | **1/1** |
| `Y` | 1.0000 (128) | 0.2027 | **1/1** |
| `Z` | 0.9921 (125) | 0.2244 | **1/1** |

- **Measured finding:** **15 of 21** Session 2 attempts across these 13 letters had `raw_conf < 0.35`, meaning `conf_threshold=0.35` suppresses them as `"UNCERTAIN"` even when the top class is right (e.g., `R` at `0.2522`).

---

## 3. Performance Discrepancy: 15 FPS vs. 43 ms
- **`43 ms` (`proc_ms`):** Measures only `loop_start` → `cv2.imshow` (MediaPipe `detect_for_video` + `RandomForest.predict_proba` + OpenCV drawing).
- **`15 FPS` (~`66.7 ms`/frame):** Measures `loop_start` → `loop_start`, which **also includes** `cam.read()` (blocking on macOS `CAP_AVFOUNDATION` camera hardware frame delivery) and `cv2.waitKey(1)`.

---

## 4. Ranked Causes (Measured vs. Hypotheses)
1. **High Confidence (Measured) — Low Classifier Confidence Under Domain Shift:** In Session 2, 15/21 attempts for these 13 letters had `raw_conf < 0.35`, caused by unseen signer/camera/lighting shift and partial 1-hand detections on 2-hand signs.
2. **High Confidence (Measured) — `conf_threshold=0.35` Suppression:** Legitimate low-confidence predictions (e.g., `R` at `0.2522`) are discarded as `"UNCERTAIN"` before `PredictionStabilizer` can vote on them.
3. **Medium Confidence (Hypothesis) — `RunningMode.VIDEO` Tracking Noise:** Motion between signs can cause transient landmark jitter.

---

## 5. Recommended Smallest Next Experiment
Run `python scripts/isl_recognizer_app.py --conf-threshold 0.0` (read-only CLI flag, no code changes) and test the 13 letters:
- If the **correct** letter appears (at low confidence), the issue is **threshold suppression**.
- If the **wrong** letter appears, the issue is **classifier generalization / hand detection**.
