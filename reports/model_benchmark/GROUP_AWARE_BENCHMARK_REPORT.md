# Group-Aware Benchmark Report

**Date:** 2026-12-19  
**Script:** `scripts/benchmark_clean_model.py`  
**Artifacts Directory:** `output/benchmark_clean/`

---

## 1. Comparison: Original Random-Split vs. Group-Aware Benchmark

| Metric / Property | Original Two-Hand Model | Group-Aware Benchmark Model |
|---|---|---|
| **Dataset** | `data/External_Alphabet/Training/` (18,198 raw) | `data/processed/External_Alphabet_Clean/` (18,054 clean) |
| **Split Methodology** | Random 80/20 stratified image-level split | Stratified **dHash-group-aware** 80/20 split (`clean_group_split.csv`) |
| **dHash Group Overlap** | Uncontrolled (near-duplicates in both splits) | **0** (verified) |
| **Effective Train Samples** | 13,443 | **13,216** (1,110 failed MediaPipe detections) |
| **Effective Test Samples** | 3,361 | **3,454** (274 failed MediaPipe detections) |
| **Accuracy** | **99.61%** (0.99613) | **99.33%** (0.99334) |
| **Macro Precision** | — | **99.30%** (0.99298) |
| **Macro Recall** | — | **99.30%** (0.99302) |
| **Macro F1** | **99.58%** (0.99576) | **99.30%** (0.99295) |
| **Weighted F1** | **99.61%** (0.99612) | **99.33%** (0.99335) |

> **Comparison Limitation:** The two models are evaluated on different test partitions (`3,361` vs. `3,454` samples) and slightly different datasets (`18,198` vs. `18,054` after removing 144 exact duplicates), so the 0.28% accuracy difference is not a direct same-sample paired test.

---

## 2. One-Hand vs. Two-Hand Performance (Test Set)

- **One-hand test samples (`hands_detected == 1`):** **98.73%** accuracy (`1,501` samples)
- **Two-hand test samples (`hands_detected == 2`):** **99.80%** accuracy (`1,953` samples)

---

## 3. Per-Class Performance Highlights

Lowest F1-score classes on the held-out test set:
- **`W`**: F1 = **0.9734** (precision 0.9624, recall 0.9846, support 130)
- **`I`**: F1 = **0.9793** (precision 0.9593, recall 1.0000, support 118)
- **`B`**: F1 = **0.9816** (precision 0.9877, recall 0.9756, support 82 — also had the highest MediaPipe detection failure rate)
- **`H`**: F1 = **0.9823** (precision 0.9929, recall 0.9720, support 143)
- **`O`**: F1 = **0.9837** (precision 0.9918, recall 0.9758, support 124)

Full per-class metrics and confusion matrix are saved in `output/benchmark_clean/classification_report.txt` and `output/benchmark_clean/confusion_matrix.csv`.

---

## 4. Final Interpretation & Next Steps

1. **Generalization to Unseen dHash Groups:** The model generalizes strongly to unseen dHash groups (**99.33%** accuracy, **99.30%** macro F1), with only a minor drop (**-0.28%**) compared to the original random split (**99.61%**).
2. **Why the Drop Is Small:** While the original random split was slightly optimistic due to near-duplicate frames, the remaining generalization is still high because `dHash` grouping isolates *near-identical* frames, **not different signers/sessions** (which are unavailable in the dataset metadata).
3. **Recommended Next Investigations:**
   - **Signer-independent / cross-dataset evaluation:** Test the benchmark model on newly collected webcam samples from unseen signers and backgrounds.
   - **Manual ISL sign verification:** Confirm all 26 classes in `reports/dataset_audit/isl_alphabet_comparison_sheet.jpg` against `references/ISLRTC_English_Alphabet.pdf`.
