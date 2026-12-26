# Webcam Hand Detection & Session 2 Diagnostic Analysis

**Date:** 2026-12-24  
**Data Source:** `output/webcam_evaluation/webcam_eval_samples.csv` (76 total rows)  
**Model:** `output/benchmark_clean/random_forest_clean_benchmark.joblib`  
**Reference:** `references/ISLRTC_English_Alphabet.pdf`

---

## 1. Session Boundary Verification
- **Session 1 (31 samples, rows 0–30):** `2026-12-19T12:20:55` to `2026-12-19T12:39:09` — 29 zero-hand failures, 2 one-hand samples (`1/31 = 3.23%` accuracy).
- **Session 2 (45 samples, rows 31–75):** `2026-12-19T12:50:36` to `2026-12-19T13:03:40` — **0 zero-hand failures**, 27 one-hand samples, 18 two-hand samples (**`15/45 = 33.33%`** raw accuracy).

---

## 2. Session 2 Per-Letter Breakdown (n = 45)

| Letter | Attempts | Attempt Details (`hands_detected`, `raw_pred`, `raw_conf`, `correct`) |
|---|---:|---|
| A | 2 | `h=1, pred=A, conf=0.5840, ok=1` \| `h=2, pred=A, conf=0.4844, ok=1` |
| B | 2 | `h=1, pred=O, conf=0.4115, ok=0` \| `h=2, pred=B, conf=0.6942, ok=1` |
| C | 2 | `h=1, pred=C, conf=0.6373, ok=1` \| `h=1, pred=C, conf=0.6766, ok=1` |
| D | 2 | `h=1, pred=Y, conf=0.2239, ok=0` \| `h=2, pred=Q, conf=0.2146, ok=0` |
| E | 2 | `h=1, pred=Q, conf=0.3959, ok=0` \| `h=1, pred=Q, conf=0.2888, ok=0` |
| F | 2 | `h=1, pred=O, conf=0.1748, ok=0` \| `h=2, pred=F, conf=0.2958, ok=1` |
| G | 2 | `h=1, pred=P, conf=0.3765, ok=0` \| `h=1, pred=S, conf=0.5940, ok=0` |
| H | 2 | `h=1, pred=M, conf=0.3960, ok=0` \| `h=2, pred=N, conf=0.1939, ok=0` |
| I | 2 | `h=1, pred=I, conf=0.2614, ok=1` \| `h=2, pred=Y, conf=0.2467, ok=0` |
| J | 3 | `h=1, pred=U, conf=0.2300, ok=0` \| `h=1, pred=L, conf=0.2024, ok=0` \| `h=2, pred=J, conf=0.4687, ok=1` |
| K | 2 | `h=1, pred=L, conf=0.3249, ok=0` \| `h=2, pred=M, conf=0.1757, ok=0` |
| L | 2 | `h=1, pred=L, conf=0.5812, ok=1` \| `h=1, pred=L, conf=0.4935, ok=1` |
| M | 2 | `h=1, pred=M, conf=0.4530, ok=1` \| `h=2, pred=E, conf=0.1391, ok=0` |
| N | 2 | `h=1, pred=M, conf=0.3898, ok=0` \| `h=2, pred=E, conf=0.1684, ok=0` |
| O | 2 | `h=1, pred=V, conf=0.3543, ok=0` \| `h=1, pred=O, conf=0.4552, ok=1` |
| P | 2 | `h=1, pred=L, conf=0.2170, ok=0` \| `h=2, pred=M, conf=0.2736, ok=0` |
| Q | 2 | `h=1, pred=P, conf=0.2875, ok=0` \| `h=2, pred=P, conf=0.4609, ok=0` |
| R | 2 | `h=1, pred=M, conf=0.4706, ok=0` \| `h=2, pred=R, conf=0.2522, ok=1` |
| S | 1 | `h=2, pred=M, conf=0.2779, ok=0` |
| T | 1 | `h=2, pred=M, conf=0.1484, ok=0` |
| U | 1 | `h=2, pred=P, conf=0.2542, ok=0` |
| V | 1 | `h=1, pred=F, conf=0.1540, ok=0` |
| W | 1 | `h=2, pred=W, conf=0.3334, ok=1` |
| X | 1 | `h=1, pred=X, conf=0.3707, ok=1` |
| Y | 1 | `h=1, pred=U, conf=0.2027, ok=0` |
| Z | 1 | `h=2, pred=W, conf=0.2244, ok=0` |

---

## 3. Measured Findings vs. Hypotheses

### Measured Findings
- **All 26 letters have insufficient samples** (`1`–`3` attempts each; `< 5` samples per letter).
- **One-hand vs. Two-hand accuracy in Session 2:**
  - `hands_detected == 1` (`n=27`): `8/27` (**29.63%**).
  - `hands_detected == 2` (`n=18`): `7/18` (**38.89%**).
- **Partial-hand detection on two-hand signs:** Letters such as `B`, `F`, `J`, and `R` were **misclassified** when `hands_detected == 1` and **correctly classified** when `hands_detected == 2`.
- **Low confidence:** Almost all misclassifications had confidence `< 0.47` (many `0.14`–`0.39`).

### Hypotheses (Require Verification)
- **ISLRTC Hand-Count Alignment:** In `references/ISLRTC_English_Alphabet.pdf`, many ISL letters (`B`, `D`, `E`, `F`, `G`, `H`, `J`, `K`, `M`, `N`, `P`, `Q`, `R`, `S`, `T`, `W`, `X`, `Y`, `Z`) are two-handed, while `C`, `I`, `L`, `O`, `U`, `V` are one-handed (exact per-letter ISLRTC verification should be confirmed visually against `references/ISLRTC_English_Alphabet_ref.png`). When a two-hand sign is captured with `hands_detected == 1`, the zeroed 2nd-hand slot causes out-of-distribution errors.
