# Phase 1 Local Dataset Audit Report

**Project:** ISL-Recognition  
**Date:** 2026-12-19  
**Artifacts Generated:**
- `reports/dataset_audit/dataset_class_counts.csv`
- `reports/dataset_audit/detection_statistics.csv`
- `reports/dataset_audit/duplicate_analysis.csv`
- `reports/dataset_audit/contact_sheets/external_alphabet_contact_sheet.jpg`
- `reports/dataset_audit/contact_sheets/isl_dataset_contact_sheet.jpg`
- `reports/dataset_audit/contact_sheets/external_numbers_contact_sheet.jpg`
- `reports/dataset_audit/isl_alphabet_comparison_sheet.jpg`

---

## 1. Verified Facts

### Dataset Composition (`dataset_class_counts.csv`)
1. **`data/External_Alphabet/Training/`**
   - **26 classes** (`A`–`Z`), **18,198 total images** (700 per class, except `H`: 699 and `I`: 699).
   - **0 corrupted/unreadable files** detected during PIL verification.
2. **`data/ISL_Dataset/`**
   - **23 classes**, **702 total images** (21–46 images per class).
   - **Missing classes:** `H`, `J`, `Y`.
   - **0 corrupted/unreadable files** detected.
3. **`data/External_Numbers/Numbers/`**
   - **10 classes** (`1`–`10`), **50 total images** (5 per class), **0 corrupted files**.

### Duplicate & Near-Duplicate Analysis (`duplicate_analysis.csv`)
1. **`External_Alphabet`:**
   - **141 exact SHA-256 duplicate groups** (144 extra identical files; 0 cross-class).
   - **2,640 dHash-identical groups** (**8,962 extra near-duplicate files**, ~49.2% of the dataset; 0 cross-class).
2. **`ISL_Dataset`:**
   - **16 exact SHA-256 duplicate groups** (16 extra files), including **8 cross-class exact duplicate groups**.
   - **17 dHash-identical groups** (17 extra files; 8 cross-class).
3. **`External_Numbers`:**
   - 0 exact duplicates; 1 dHash-identical cross-class pair.

### Landmark Extraction Audit (`detection_statistics.csv` & Existing CSVs)
1. **`External_Alphabet` (MediaPipe `HandLandmarker`, `num_hands=2`, `min_conf=0.3`):**
   - **18,198** total images -> **16,804** detected (**92.34%**): **7,695** one-hand + **9,109** two-hand; **1,394** zero-hand failures.
   - Matches `output/external_alphabet_two_hand.csv` (**16,804 rows**, **0 malformed rows**, `('1','0'): 7695`, `('1','1'): 9109`) exactly.
   - Lowest detection classes: `B` (76.43%, 165 failed), `V` (76.43%, 165 failed), `D` (79.71%), `Z` (80.86%), `O` (82.71%).
2. **`ISL_Dataset`:**
   - With `num_hands=2`: **541 / 702** detected (**77.07%**): **302** one-hand + **239** two-hand; **161** zero-hand failures.
   - Existing `output/landmarks.csv` (`num_hands=1`): **529 rows**, **0 malformed rows**.
   - Lowest detection classes: `M` (53.85%), `B` (60.53%), `G` (62.07%), `I` (63.33%), `L` (66.67%).

### Recognition Methodology (`scripts/train_two_hand_model.py` & `scripts/train_model.py`)
- Both training scripts use `train_test_split(..., test_size=0.20, random_state=42, stratify=y)` — a **random stratified split** at the image level, with no group-aware or source-aware splitting.

---

## 2. Probable Findings

1. **99.61% Accuracy Inflation Risk (Data Leakage via Near-Duplicates):**
   - Because **49.2% of `External_Alphabet`** consists of dHash-identical near-duplicates (plus 144 exact duplicates) and `train_two_hand_model.py` uses a random 80/20 stratified split, near-identical frames/images are almost certainly present in both training and test sets. This strongly inflates the reported **99.61%** test accuracy.
2. **ISL vs. ASL Identity:**
   - `External_Alphabet` contains **9,109 two-hand detections** (over half of detected samples), which is consistent with **Indian Sign Language (ISL)** (where many letters are two-handed, unlike ASL which is predominantly one-handed). However, visual verification against `references/ISLRTC_English_Alphabet.pdf` using `reports/dataset_audit/isl_alphabet_comparison_sheet.jpg` is required to confirm class-by-class alignment.

---

## 3. Unknown Information (Requires Investigation)

- **Dataset Provenance:** Original download URLs, Kaggle dataset names, and collection protocols for `External_Alphabet`, `ISL_Dataset`, and `External_Numbers` are not recorded in local files.
- **Signer / Session Metadata:** Filenames (`0.jpg`, `1.jpg`, etc.) do not encode signer IDs or recording sessions, making true signer-independent splitting impossible without external metadata.
- **Manual Sign Verification:** `reports/dataset_audit/isl_alphabet_comparison_sheet.jpg` should be manually compared against `references/ISLRTC_English_Alphabet.pdf` to flag any mislabeled or non-ISL signs.

---

## 4. Potential Problems

1. **Cross-Class Exact Duplicates in `ISL_Dataset`:** 8 exact duplicate groups span multiple class folders, indicating label noise.
2. **High Detection Failure in Specific Classes:** `B` and `V` in `External_Alphabet` fail MediaPipe detection in **23.57%** of images; `M` in `ISL_Dataset` fails in **46.15%**.
3. **Missing Classes in `ISL_Dataset`:** `H`, `J`, and `Y` are absent.

---

## 5. Recommended Next Experiments

1. **Deduplicated / Group-Aware Evaluation:** Deduplicate `External_Alphabet` by perceptual hash (dHash) or group by dHash cluster using `GroupShuffleSplit` / `StratifiedGroupKFold` to measure true generalization accuracy without near-duplicate leakage.
2. **Manual Audit of `isl_alphabet_comparison_sheet.jpg`:** Compare against `references/ISLRTC_English_Alphabet.pdf` to verify all 26 classes.
3. **Clean `ISL_Dataset`:** Remove the 8 cross-class exact duplicates and collect samples for missing classes (`H`, `J`, `Y`).
