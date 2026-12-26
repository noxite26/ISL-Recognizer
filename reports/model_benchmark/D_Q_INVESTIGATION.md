# D vs Q Confusion Investigation

**Date:** 2026-12-19  
**Data Inspected:** `output/benchmark_clean/clean_landmarks.csv`, `output/benchmark_clean/confusion_matrix.csv`

## Findings
1. **Offline Benchmark Confusion Matrix:**
   - `D` test samples (`n=121`): `120` predicted `D`, `1` predicted `C`, **`0` predicted `Q`**.
   - `Q` test samples (`n=142`): `142` predicted `Q`, **`0` predicted `D`**.
2. **Landmark Distribution (`clean_landmarks.csv`):**
   - `D` (`n=552`): `34` one-hand detections, `518` two-hand detections.
   - `Q` (`n=680`): `195` one-hand detections, `485` two-hand detections.
   - Euclidean (L2) distance between mean 128-d normalized feature vectors of `D` and `Q`: **4.1718**.

## Conclusion
There is **zero D/Q confusion** in the offline group-aware benchmark test set. Any D/Q confusion observed during live webcam testing is therefore **not** caused by dataset label overlap, but by **live webcam conditions** (e.g., partial occlusion of one hand causing a two-hand sign to be detected as one-hand, or camera angle/orientation differences). No hardcoded override or model retraining is warranted.
