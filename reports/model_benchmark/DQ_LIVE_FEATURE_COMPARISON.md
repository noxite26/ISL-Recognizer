# Live D vs Q Feature Comparison Report

**Date:** 2026-12-25  
**Diagnostic CSV:** `output/dq_diagnostic/dq_diagnostic_samples.csv` (`n=20`: 10 `D`, 10 `Q`, all 2-hand)  
**Training Features:** `output/benchmark_clean/clean_landmarks.csv` (`split == "train"`)  
**Model:** `output/benchmark_clean/random_forest_clean_benchmark.joblib`

---

## 1. Pipeline Parity Check
- **Feature ordering, normalization, hand-slot assignment, and missing-hand handling** in `scripts/webcam_evaluation.py` (`prepare_features`) are identical to `scripts/benchmark_clean_model.py` (`extract_and_normalize`): left-to-right wrist sorting (`points[0, 0]`), midpoint wrist-centering, max L2 scaling, zeroed missing-hand slots, 128 features.
- **Note on Offline Model Replay:** Direct `joblib.load()` + `predict_proba()` could not be executed in this environment because system `python3` lacks `joblib`/`scikit-learn` (and `/tmp/audit_venv` is not present), so model predictions/confidences are taken directly from `dq_diagnostic_samples.csv`.

---

## 2. Measured Distance & Nearest-Neighbor Analysis (128-d Euclidean)

### Training Within-Class Variation
- **`Train D` (`n=431`):** mean distance to centroid = **`0.7397`** (max `5.1835`) — very tight cluster.
- **`Train Q` (`n=538`):** mean distance to centroid = **`1.9094`** (max `4.3939`).
- **`Train E` (`n=550`):** mean distance to centroid = **`1.8064`** (max `4.6625`).
- **`Train R` (`n=553`):** mean distance to centroid = **`2.4379`** (max `3.5740`).

### Live `D` (`n=10`, predicted `E` 9x, `Q` 1x)
- **Closest training centroids to live `D` centroid:** `E` (**`2.0974`**), `Q` (`2.2038`), `M` (`2.2532`), `A` (`2.4274`), `F` (`2.5281`).
- **1-Nearest-Neighbor (1-NN) training classes:** **`E` (9/10)**, **`Q` (1/10)**; mean 1-NN distance = **`1.8008`**.

### Live `Q` (`n=10`, predicted `R` 10x)
- **Closest training centroids to live `Q` centroid:** `P` (`1.6896`), `D` (`1.9336`), `F` (`2.4760`), `G` (`2.6447`), `R` (`2.7299`).
- **1-NN training classes:** **`R` (9/10)**, **`P` (1/10)**; mean 1-NN distance = **`1.4258`**.

---

## 3. Conclusions (Measured Evidence vs. Hypotheses)
- **Measured Evidence:** In the 128-d normalized feature space, the live `D` vectors are geometrically closer to RealSign's `E` (9/10 1-NN) and `Q` (1/10 1-NN) than to `D`, and the live `Q` vectors are closer to RealSign's `R` (9/10 1-NN) than to `Q`. Their 1-NN distances (`1.8008` and `1.4258`) fall within normal training within-class variation (`1.81`–`2.44`).
- **Interpretation:** The Random Forest is **not** failing due to a feature-pipeline bug or erratic decision boundary; it is predicting the exact classes (`E` and `R`) whose training samples are closest to the live hand poses.
- **Hypothesis:** The live webcam `D` and `Q` poses (camera angle, wrist/finger orientation, or RealSign-vs-ISLRTC sign-style differences) map into the `E` and `R` regions of RealSign's training distribution.
