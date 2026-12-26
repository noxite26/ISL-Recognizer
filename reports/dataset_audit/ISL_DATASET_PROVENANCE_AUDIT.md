# ISL Dataset Provenance & Compatibility Audit

**Date:** 2026-12-24  
**Scope:** Read-only provenance and ISLRTC compatibility audit of `data/ISL_Dataset/` and `data/External_Alphabet/Training/`.  
**Reference:** `references/ISLRTC_English_Alphabet.pdf` (and `references/ISLRTC_English_Alphabet_ref.png`)

---

## 1. `data/ISL_Dataset/`

- **Dataset Source & Provenance:** **Unverified.** No download URL, Kaggle link, or collection metadata is recorded in the repository (`README.md`, `DATASET_INVENTORY.md`, `scripts/`). `scripts/collect_samples.py` exists for local sample collection, suggesting it may be locally collected/curated, but this cannot be confirmed from file metadata alone.
- **Claimed Sign Language:** Indian Sign Language (implied by folder name `ISL_Dataset`).
- **Evidence Observed:**
  - **23 classes** (`A`–`G`, `I`, `K`–`X`, `Z`), **702 total images**.
  - MediaPipe `HandLandmarker` (`num_hands=2`) detected **302 one-hand** and **239 two-hand** samples (`541 / 702 = 77.07%` detection rate).
  - **16 exact SHA-256 duplicate groups**, including **8 cross-class exact duplicate groups** (`reports/dataset_audit/duplicate_analysis.csv`).
- **Compatibility with `references/ISLRTC_English_Alphabet.pdf`:** **Partially unverified / Incomplete.** Visual side-by-side samples are available in `reports/dataset_audit/isl_alphabet_comparison_sheet.jpg`, but full class-by-class sign verification against the ISLRTC chart requires manual sign-language expert review.
- **Missing or Questionable Classes:**
  - **Missing:** `H`, `J`, `Y`.
  - **Questionable:** 8 cross-class exact duplicate groups indicate label noise.
- **Risks:** Small sample size (21–46/class), missing 3 letters, cross-class label duplicates, and unverified provenance.
- **Final Verdict:** **UNVERIFIED**

---

## 2. `data/External_Alphabet/Training/`

- **Dataset Source & Provenance:** **Unverified.** No download URL, Kaggle dataset slug, or author/license metadata exists in the repository.
- **Claimed Sign Language:** Used as the primary ISL alphabet training dataset in `scripts/extract_two_hand_landmarks.py` and `scripts/train_two_hand_model.py`, though the folder name itself (`External_Alphabet`) does not specify ISL.
- **Evidence Observed:**
  - **26 classes** (`A`–`Z`), **18,198 total images** (700/class; `H`: 699, `I`: 699).
  - MediaPipe `HandLandmarker` (`num_hands=2`) detected **7,695 one-hand** and **9,109 two-hand** samples (`16,804 / 18,198 = 92.34%` detection rate). The presence of 9,109 two-hand detections is structurally consistent with ISL (which uses two-handed signs for many letters, unlike ASL), **but hand count alone does not prove ISL identity**.
  - Contains **141 exact SHA-256 duplicate groups** (144 extra files) and **2,640 dHash-identical groups** (8,962 extra near-duplicate files).
- **Compatibility with `references/ISLRTC_English_Alphabet.pdf`:** **Unverified (Requires manual visual review).** Representative samples are compiled alongside `ISL_Dataset` in `reports/dataset_audit/isl_alphabet_comparison_sheet.jpg` for comparison against `references/ISLRTC_English_Alphabet.pdf`.
- **Missing or Questionable Classes:**
  - No missing classes (`A`–`Z` all present).
  - Highest MediaPipe detection failures in `B` (76.43% success) and `V` (76.43% success).
- **Risks:** Unverified external provenance/licensing, near-duplicate session frames (~49.2%), no signer/session metadata, and unverified class-by-class alignment with ISLRTC ISL standards.
- **Final Verdict:** **UNVERIFIED**
