# Live Recognition Error Audit (`--conf-threshold 0.0`)

**Date:** 2026-12-25  
**Application:** `scripts/isl_recognizer_app.py`  
**Model:** `output/benchmark_clean/random_forest_clean_benchmark.joblib`

---

## 1. Complete Live Prediction Pipeline
1. `cam.read()` captures a 640×480 BGR frame (`CAP_AVFOUNDATION`).
2. Frame is converted to RGB (**unmirrored**) and passed to `HandLandmarker.detect_for_video(mp_img, ts_ms)` (`num_hands=2`, `min_hand_detection_confidence=0.3`, `min_hand_presence_confidence=0.3`, `min_tracking_confidence=0.3`).
3. `prepare_features(res.hand_landmarks)` sorts hands left-to-right (`points[0, 0]`), centers at the midpoint of active wrists, scales by max L2 norm, zeros missing-hand slots, and appends 2 presence flags (`128` features).
4. `classifier.predict_proba(feats)[0]` outputs 26 class probabilities (`A`–`Z`).
5. `PredictionStabilizer.update()` (`history_size=8`, `min_votes=4`, `conf_threshold=0.0`) smooths over recent frames and clears after `5` zero-hand frames.
6. `cv2.flip(frame, 1)` mirrors **only** the display window.

---

## 2. Confirmed Implementation Findings
- **Model & Feature Parity:** `isl_recognizer_app.py` loads `output/benchmark_clean/random_forest_clean_benchmark.joblib` and uses the **exact** 128-d feature pipeline from `scripts/benchmark_clean_model.py` (no code bug in ordering, centering, scaling, or missing-hand handling).
- **Display vs. Inference Mirroring:** The preview is mirrored while inference is unmirrored. This does not break left-to-right sorting relative to static camera images, **but** can cause the user to mirror asymmetric two-hand signs when looking at the screen.
- **Temporal Stabilization (`--conf-threshold 0.0`):** With `conf_threshold=0.0`, no frames are filtered out; `history_size=8, min_votes=4` only smooths transitions and does **not** cause systematic `M -> W`, `N -> W`, `Q -> P`, `P -> Q`, or `Y -> R` swaps.

---

## 3. Per-Letter Error Analysis (Observed vs. ISLRTC & Training)
- **`D -> E, Q`**: Matches `DQ_LIVE_FEATURE_COMPARISON.md` (live `D` 1-NN = `E` 9/10, `Q` 1/10).
- **`P -> Q` and `Q -> P`**: Symmetric confusion between two-hand index-and-ring/loop signs.
- **`M -> W` and `N -> W`**: Multi-finger extended/crossed two-hand signs collapsing to `W`.
- **`K -> C`, `V -> F/E`, `G -> S/Y`, `H -> M`, `T -> Q`, `W -> Z`, `Y -> R`**: All 12 letters have `0.9734`–`1.0000` offline benchmark F1, confirming the errors occur **only under live webcam domain shift** (unseen signer, camera angle, background, and `RunningMode.VIDEO` landmark noise/occlusion).

---

## 4. Most Likely Causes (Ranked by Evidence)
1. **High Confidence (Measured in `DQ_LIVE_FEATURE_COMPARISON.md`) — Signer & Camera-Angle Domain Shift:** The Random Forest was trained on RealSign images without signer-independent splitting; live webcam 128-d poses fall into neighboring class regions (`E`, `W`, `P`, `Q`, `R`).
2. **Medium Confidence (Observed in Session 2) — Partial 1-Hand Detection on 2-Hand Signs:** Overlapping two-hand signs (`G`, `H`, `K`, `M`, `N`, `P`, `Q`, `T`, `W`, `Y`) can drop to `hands_detected == 1`, zeroing out the 2nd hand slot.
3. **Medium Confidence (Code Inspection) — Mirrored Preview Disorientation:** User sees a mirrored feed while trying to match asymmetric ISLRTC illustrations.

---

## 5. Missing Evidence & Limitations
- `isl_recognizer_app.py` does not log per-frame `hands_detected`, `raw_pred`, `raw_conf`, or top-3 probabilities during live use, so exact hand counts during these 12 specific errors are not recorded.

---

## 6. Recommended Next Diagnostic Experiment
Run a **1-sample-per-letter (`12` letters) diagnostic capture** logging `(actual_label, hands_detected, top_3_preds, top_3_probs)` to verify whether `hands_detected == 2` was achieved for the 11 two-hand signs (`D, G, H, K, M, N, P, Q, T, W, Y`) and `1` for `V`.
