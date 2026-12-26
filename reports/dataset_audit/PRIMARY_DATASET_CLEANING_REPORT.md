# Primary Dataset Cleaning & Evaluation Preparation Report

**Dataset:** `data/External_Alphabet/Training/` -> `data/processed/External_Alphabet_Clean/`  
**Date:** 2026-12-19  
**Artifacts Generated:**
- `data/processed/External_Alphabet_Clean/` (18,054 retained images across 26 classes)
- `reports/dataset_audit/duplicate_groups_contact_sheet.jpg`
- `reports/dataset_audit/excluded_exact_duplicates.csv`
- `reports/dataset_audit/clean_group_split.csv`

---

## 1. Original Dataset Statistics
- **Source:** `data/External_Alphabet/Training/` (preserved untouched)
- **Classes:** 26 (`A`–`Z`)
- **Total Images:** 18,198 (700 per class; `H`: 699, `I`: 699)
- **Corrupted Files:** 0

---

## 2. Duplicate Investigation Methodology & Findings
- **Exact Duplicates (SHA-256):**
  - Identified **141 exact duplicate groups** containing **144 extra identical files** (0 cross-class).
- **Near-Duplicates (64-bit dHash):**
  - Computed 8x8 grayscale horizontal gradient hashes (`pixels[:, 1:] > pixels[:, :-1]`).
  - Identified **2,640 dHash-identical groups** (**8,962 extra near-duplicate files**).
  - Visual inspection of the largest groups (`reports/dataset_audit/duplicate_groups_contact_sheet.jpg`) confirms these are **burst/video-frame sequences** from the same signing session rather than unrelated hand configurations.
  - Because near-duplicates are genuine session frames rather than corrupted data, **only exact SHA-256 duplicates were removed**, while near-duplicates were **grouped** for split isolation.

---

## 3. Clean Dataset (`data/processed/External_Alphabet_Clean/`)
- **Retained Images:** **18,054** (all 26 classes preserved)
- **Excluded Images:** **144** exact SHA-256 duplicates (logged in `reports/dataset_audit/excluded_exact_duplicates.csv`).

---

## 4. Dataset Identity & Provenance
- **Provenance:** Original download URL / Kaggle source and signer/session IDs are **not recorded** in local project files and remain **unverified**.
- **ISL vs. Other Sign Languages:**
  - `External_Alphabet` exhibits both one-hand (7,695) and two-hand (9,109) detections, which is structurally consistent with ISL, **but hand count alone does not prove ISL identity**.
  - A side-by-side visual comparison sheet (`reports/dataset_audit/isl_alphabet_comparison_sheet.jpg`) was generated against `references/ISLRTC_English_Alphabet.pdf`.
  - **Status:** **Requires manual visual verification** of all 26 classes against `references/ISLRTC_English_Alphabet.pdf` before declaring `External_Alphabet` a verified ISL dataset.

---

## 5. Independent Evaluation Preparation (`clean_group_split.csv`)
- **Method:** Stratified **dHash-group-aware** 80/20 split (`seed=42`) on the 18,054 retained images.
- **Result:**
  - **Train:** **14,326** images (79.35%)
  - **Test:** **3,728** images (20.65%)
  - **Per-class test counts:** 132 to 201 images across all 26 classes.
  - **Group isolation:** **0 dHash-group overlap** between train and test.
- **Limitation:** Because signer/session metadata is unavailable in filenames (`0.jpg`, `1.jpg`, ...), `dHash` grouping prevents near-identical frame leakage, but **cannot guarantee signer-independent splitting** (the same signer in slightly different poses may appear in both splits).

---

## 6. Recommended Evaluation Methodology
1. **Use `reports/dataset_audit/clean_group_split.csv`** for all future Phase 2 model evaluations on `External_Alphabet_Clean` instead of random image-level `train_test_split`.
2. **Manually verify** `reports/dataset_audit/isl_alphabet_comparison_sheet.jpg` against `references/ISLRTC_English_Alphabet.pdf` to confirm ISL label validity.
