# Dataset Inventory

This document inventories the local image datasets used in the **ISL-Recognition** project. The `data/` directory is excluded from Git via `.gitignore` and must be obtained separately.

> **Note:** Original source URLs / Kaggle links and whether every image in `External_Numbers` or `ISL_Dataset` contains one or two hands could not be verified from local files alone and are marked as **Requires investigation**.

---

## 1. `data/External_Alphabet/Training/` (Primary Two-Hand Alphabet Dataset)

- **Used by:** `scripts/extract_two_hand_landmarks.py` -> `output/external_alphabet_two_hand.csv` -> `scripts/train_two_hand_model.py`
- **Original source / Kaggle link:** Requires investigation (not recorded in local metadata).
- **Hand count:** Supports **one or two hands** (extracted with `num_hands=2` in MediaPipe `HandLandmarker`; `output/model/metadata_two_hand.json` records `hand_count: 2` with `presence_features: 2`).
- **Folder structure:** `data/External_Alphabet/Training/<CLASS_LABEL>/*.jpg`
- **Classes:** 26 classes (`A`–`Z`)
- **Total images:** **18,198**
  - **700** images each for `A`, `B`, `C`, `D`, `E`, `F`, `G`, `J`, `K`, `L`, `M`, `N`, `O`, `P`, `Q`, `R`, `S`, `T`, `U`, `V`, `W`, `X`, `Y`, `Z`
  - **699** images each for `H`, `I`
- **Preprocessing & filtering:**
  - MediaPipe `HandLandmarker` (`IMAGE` mode, `num_hands=2`, `min_hand_detection_confidence=0.3`, `min_hand_presence_confidence=0.3`).
  - Detected hands are sorted left-to-right by wrist x-coordinate, wrist-centered/normalized, and paired with 2 binary presence flags (`128` features total).
  - After dropping samples with missing landmarks/unusable detections, `output/model/metadata_two_hand.json` records **16,804** usable samples (**13,443** training / **3,361** testing).
- **Known limitations:**
  - 1,394 images did not yield usable landmarks or were filtered out during extraction/training.
  - Original dataset split/source provenance is not documented locally.

---

## 2. `data/ISL_Dataset/` (Single-Hand / Local Alphabet Dataset)

- **Used by:** `scripts/extract_landmarks.py` -> `output/landmarks.csv` -> `scripts/train_model.py`
- **Original source / Kaggle link:** Requires investigation (locally collected/curated; `scripts/collect_samples.py` also exists for sample collection).
- **Hand count:** Extracted with single-hand pipeline (`63` coordinate features; `77` with angles). Whether all raw images contain strictly one hand requires investigation.
- **Folder structure:** `data/ISL_Dataset/<CLASS_LABEL>/*.jpg`
- **Classes:** 23 classes (`A`, `B`, `C`, `D`, `E`, `F`, `G`, `I`, `K`, `L`, `M`, `N`, `O`, `P`, `Q`, `R`, `S`, `T`, `U`, `V`, `W`, `X`, `Z`)
  - **Missing classes:** `H`, `J`, `Y`
- **Total images:** **702**
  - `A`: 25, `B`: 38, `C`: 34, `D`: 34, `E`: 46, `F`: 21, `G`: 29, `I`: 30, `K`: 36, `L`: 36, `M`: 26, `N`: 24, `O`: 38, `P`: 30, `Q`: 38, `R`: 26, `S`: 29, `T`: 31, `U`: 27, `V`: 25, `W`: 28, `X`: 24, `Z`: 27
- **Preprocessing & filtering:**
  - Images where MediaPipe failed to detect a hand are logged in `output/missed_images.csv` and visualized in `output/missed_contact_sheet.jpg` via `scripts/inspect_missed.py`.
- **Known limitations:**
  - Small sample size (21–46 images per class).
  - Missing 3 alphabet classes (`H`, `J`, `Y`).
  - Single-hand baseline achieved 66.04% accuracy (coordinates) and 64.15% (coordinates + angles) per `output/model/comparison.json`.

---

## 3. `data/External_Numbers/Numbers/`

- **Used by:** Not referenced in the current training scripts (requires investigation).
- **Original source / Kaggle link:** Requires investigation.
- **Hand count:** Requires investigation.
- **Folder structure:** `data/External_Numbers/Numbers/<CLASS_LABEL>/`
- **Classes:** 10 classes (`1`–`10`)
- **Total images:** **50** (5 images per class)
- **Known limitations:** Very small sample count (5 per class); not integrated into current training/inference scripts.
