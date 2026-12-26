# ISL-Recognition

Indian Sign Language (ISL) alphabet recognition using **MediaPipe HandLandmarker** for 3D hand landmark extraction and **scikit-learn Random Forest** classifiers, supporting both single-hand and two-hand ISL signs (A–Z) with real-time webcam inference.

---

## Technologies & Libraries

- **Python 3.12**
- **MediaPipe** (`mediapipe`) — `HandLandmarker` (`models/hand_landmarker.task`)
- **OpenCV** (`opencv-python`) — Image loading and real-time webcam capture
- **scikit-learn** (`scikit-learn`) — `RandomForestClassifier`, train/test splitting, evaluation metrics
- **NumPy & Pandas** (`numpy`, `pandas`) — Feature engineering and CSV handling
- **Joblib** (`joblib`) — Model serialization (tracked via Git LFS)

---

## Project Structure

```text
ISL-Recognition/
├── data/                         # Local image datasets (excluded from Git)
├── models/
│   └── hand_landmarker.task      # Pretrained MediaPipe HandLandmarker model
├── output/
│   ├── landmarks.csv             # Extracted single-hand landmarks
│   ├── external_alphabet_two_hand.csv  # Extracted two-hand landmarks
│   ├── missed_images.csv         # Log of images with failed hand detection
│   ├── missed_contact_sheet.jpg  # Visual grid of missed detections
│   └── model/                    # Trained .joblib models, metadata JSONs, confusion matrices
├── references/
│   └── ISLRTC_English_Alphabet.pdf
├── scripts/
│   ├── collect_samples.py        # Collect custom dataset samples
│   ├── extract_landmarks.py      # Single-hand landmark extraction
│   ├── extract_two_hand_landmarks.py  # Two-hand landmark extraction
│   ├── inspect_missed.py         # Inspect failed hand detections
│   ├── train_model.py            # Train single-hand Random Forest models
│   ├── train_two_hand_model.py   # Train two-hand Random Forest model (99.61% test accuracy)
│   ├── live_test.py              # Single-hand webcam inference
│   └── live_test_two_hand.py     # Two-hand webcam inference
├── DATASET_INVENTORY.md          # Detailed dataset documentation
├── requirements.txt
└── README.md
```

---

## Installation

1. Clone the repository (ensure Git LFS is installed for `.joblib` model files):
   ```bash
   git clone https://github.com/noxite26/ISL-Recognizer.git
   cd ISL-Recognizer
   ```

2. Create and activate a virtual environment, then install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

---

## Dataset Setup (Required for Training)

Image datasets are **excluded from Git** (`data/` is in `.gitignore`) due to their size (~850 MiB) and must be obtained separately. See [DATASET_INVENTORY.md](DATASET_INVENTORY.md) for class counts and details.

Expected local directory structure:
```text
data/
├── External_Alphabet/
│   └── Training/
│       ├── A/
│       ├── B/
│       └── ... (A–Z)
└── ISL_Dataset/
    ├── A/
    ├── B/
    └── ...
```

---

## Usage

### 1. Landmark Extraction
- **Two-hand alphabet (recommended):**
  ```bash
  python scripts/extract_two_hand_landmarks.py
  ```
- **Single-hand dataset:**
  ```bash
  python scripts/extract_landmarks.py
  ```

### 2. Model Training
- **Two-hand model** (128 features: 2 hands × 21 landmarks × 3 coords + 2 presence flags; 99.61% test accuracy):
  ```bash
  python scripts/train_two_hand_model.py
  ```
- **Single-hand baseline models:**
  ```bash
  python scripts/train_model.py
  ```

### 3. Launch the Continuous ISL Recognizer (Final Prototype)
```bash
python scripts/isl_recognizer_app.py
```
- **Controls:**
  - `S`: Start / Stop camera
  - `R`: Toggle ISLRTC ISL Alphabet Reference window
  - `C`: Clear current prediction history
  - `Q` or `ESC`: Quit
- **Configurable smoothing flags:** `--history-size` (default `8`), `--min-votes` (default `4`), `--conf-threshold` (default `0.35`), `--no-hand-clear` (default `5`).
- **12-letter live error diagnostic mode** (`D, G, H, K, M, N, P, Q, T, V, W, Y` — 10 valid/letter, logs top-3 probs + 128 features + unmirrored snapshot):
  ```bash
  python scripts/isl_recognizer_app.py --diagnostic
  ```

### 4. Evaluation & Diagnostic Tools
- **Two-hand webcam evaluation:**
  ```bash
  python scripts/webcam_evaluation.py --stabilize
  ```
  - **Controls:** Click any `A`–`Z` button (or press `[` / `]`) to select the ground-truth letter, press `SPACE` or `ENTER` to start a 3-second capture, press `R` to toggle the ISLRTC ISL Alphabet Reference window, and press `Q` or `ESC` to quit.
- **Controlled 5-letter diagnostic (`A`–`E`):** `python scripts/webcam_evaluation.py --controlled --stabilize`
- **D vs Q diagnostic capture:** `python scripts/webcam_evaluation.py --dq-diagnostic`
- **Two-hand live test:**
  ```bash
  python scripts/live_test_two_hand.py
  ```
- **Analyze collected webcam evaluation samples:**
  ```bash
  python scripts/analyze_webcam_evaluation.py
  ```
