# ISLRTC Reference & Webcam Alignment Audit

**Date:** 2026-12-24  
**Scope:** Read-only visual and configuration audit of `references/ISLRTC_English_Alphabet_ref.png`, `scripts/webcam_evaluation.py`, and Session 2 (`output/webcam_evaluation/webcam_eval_samples.csv`, rows 31–75).

---

## 1. Official ISLRTC Alphabet Hand Configurations (A–Z)
From visual inspection of `references/ISLRTC_English_Alphabet_ref.png`:
- **One-hand signs (6):** `C`, `I` (index finger near eye/face), `L`, `O`, `U`, `V`.
- **Two-hand signs (20):** `A`, `B`, `D`, `E`, `F`, `G`, `H`, `J`, `K`, `M`, `N`, `P`, `Q`, `R`, `S`, `T`, `W`, `X`, `Y`, `Z`.

---

## 2. Comparison with Session 2 Webcam Samples (`n = 45`)
- **One-hand ISLRTC letters (`C`, `I`, `L`, `O`, `U`, `V`):**
  - `C` (2/2, `h=1`), `L` (2/2, `h=1`), `O` (1/2, `h=1`), `I` (1/2; `h=1` was correct, `h=2` was wrong), `U` (0/1, `h=2` detected!), `V` (0/1, `h=1`).
- **Two-hand ISLRTC letters:**
  - Frequent **1-hand-only detections** (`h=1`) occurred on two-hand signs: `B`, `D`, `E` (2/2), `F`, `G` (2/2), `H`, `J` (2/3), `K`, `M`, `N`, `P`, `Q`, `R`, `X`, `Y`.
  - When `h=2` was detected on two-hand signs, `A`, `B`, `F`, `J`, `R`, `W` succeeded, whereas `D`, `H`, `K`, `M`, `N`, `P`, `Q`, `S`, `T`, `Z` still failed (low confidence `0.14`–`0.46`).

---

## 3. Webcam Evaluation Implementation Audit (`scripts/webcam_evaluation.py`)
- **Camera preview:** **Mirrored** (`display_cam = cv2.flip(frame, 1)`).
- **Inference input:** **Unmirrored** (`rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` before flipping).
- **Left/right hand labels:** MediaPipe handedness labels are **not** used; hands are sorted **left-to-right by wrist x-coordinate** (`detected.sort(key=lambda pts: float(pts[0, 0]))`).
- **Sorting consistency:** Identical to `scripts/benchmark_clean_model.py` and `scripts/train_two_hand_model.py`.
- **Reference visibility:** Yes — pressing `R` toggles `ISLRTC ISL Alphabet Reference` (`references/ISLRTC_English_Alphabet_ref.png`), which remains visible during the 3-second countdown.

---

## 4. Identified Mismatches
1. **Mirrored Preview vs. Unmirrored Inference:** The user sees a mirrored preview (like a mirror) while the model receives the unmirrored frame. This does not break left-to-right sorting relative to static camera images, but can disorient the user when matching asymmetric two-hand illustrations from `ISLRTC_English_Alphabet_ref.png`.
2. **Two-Hand Occlusion:** Overlapping two-hand ISLRTC signs (`E`, `G`, `M`, `N`, `Q`, `S`, `T`) frequently drop to `hands_detected == 1` in `RunningMode.VIDEO` (`min_hand_detection_confidence=0.3`), zeroing out the 2nd hand slot.

---

## 5. Recommended Smallest Useful Next Experiment
Collect **5–10 controlled webcam samples per letter** (starting with 5–10 letters) where the user **verifies `hands_detected` matches the ISLRTC hand count** (1 for `C/I/L/O/U/V`, 2 for the remaining 20) before recording, and run `scripts/analyze_webcam_evaluation.py` to separate **MediaPipe detection/occlusion errors** from **classifier generalization errors**.
