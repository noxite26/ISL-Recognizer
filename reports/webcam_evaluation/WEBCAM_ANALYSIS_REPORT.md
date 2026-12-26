# Webcam Evaluation Analysis Report

> **Scope Disclaimer:** This is a **small, user-specific webcam evaluation**, not a signer-independent validation or general ISL recognition accuracy benchmark.

## Overall Metrics
- **Total Samples:** 76
- **Raw Classification Accuracy:** 21.05%
- **Stabilized Classification Accuracy:** 21.05%
- **Hand-Detection Failures (`hands_detected == 0`):** 29 (38.16%)

## D vs Q Live Confusion
- **`D` predicted as `Q`:** 1
- **`Q` predicted as `D`:** 0

## Low-Sample Letters (< 5 samples)
- A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z

## Output Files
- `per_letter_metrics.csv`
- `webcam_confusion_matrix.csv`
