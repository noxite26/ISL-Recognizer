import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "output" / "webcam_evaluation" / "webcam_eval_samples.csv"
DEFAULT_OUT = ROOT / "reports" / "webcam_evaluation"
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
REQUIRED_COLS = {
    "timestamp", "actual_label", "raw_pred", "raw_conf",
    "stabilized_pred", "hands_detected", "raw_correct", "stabilized_correct",
}


def analyze_csv(csv_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Evaluation CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = REQUIRED_COLS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {sorted(missing_cols)}")

    # Drop completely empty rows or rows missing actual_label
    df = df.dropna(subset=["actual_label"]).copy()
    df["actual_label"] = df["actual_label"].astype(str).str.strip().str.upper()
    df["raw_pred"] = df["raw_pred"].fillna("NONE").astype(str).str.strip().str.upper()
    df["stabilized_pred"] = df["stabilized_pred"].fillna("NONE").astype(str).str.strip().str.upper()
    df["hands_detected"] = pd.to_numeric(df["hands_detected"], errors="coerce").fillna(0).astype(int)
    df["raw_correct"] = (df["actual_label"] == df["raw_pred"]).astype(int)
    df["stabilized_correct"] = (df["actual_label"] == df["stabilized_pred"]).astype(int)

    total = len(df)
    raw_acc = float(df["raw_correct"].mean()) if total else 0.0
    stab_acc = float(df["stabilized_correct"].mean()) if total else 0.0
    no_hand_count = int((df["hands_detected"] == 0).sum())
    no_hand_pct = (100.0 * no_hand_count / total) if total else 0.0

    # Per-letter metrics
    per_letter = []
    for ch in LETTERS:
        sub = df[df["actual_label"] == ch]
        n = len(sub)
        per_letter.append({
            "letter": ch,
            "samples": n,
            "low_sample_flag": n < 5,
            "raw_accuracy": round(float(sub["raw_correct"].mean()), 4) if n else None,
            "stabilized_accuracy": round(float(sub["stabilized_correct"].mean()), 4) if n else None,
            "zero_hand_failures": int((sub["hands_detected"] == 0).sum()),
        })
    per_letter_df = pd.DataFrame(per_letter)
    per_letter_df.to_csv(out_dir / "per_letter_metrics.csv", index=False)

    # Confusion matrix (raw_pred)
    all_labels = sorted(set(LETTERS) | set(df["raw_pred"].unique()))
    cm = pd.crosstab(
        df["actual_label"],
        df["raw_pred"],
        rownames=["actual"],
        colnames=["predicted"],
    ).reindex(index=LETTERS, columns=all_labels, fill_value=0)
    cm.to_csv(out_dir / "webcam_confusion_matrix.csv")

    # D vs Q live confusion
    d_as_q = int(((df["actual_label"] == "D") & (df["raw_pred"] == "Q")).sum())
    q_as_d = int(((df["actual_label"] == "Q") & (df["raw_pred"] == "D")).sum())

    low_sample_letters = [r["letter"] for r in per_letter if r["low_sample_flag"]]

    md = [
        "# Webcam Evaluation Analysis Report",
        "",
        "> **Scope Disclaimer:** This is a **small, user-specific webcam evaluation**, not a signer-independent validation or general ISL recognition accuracy benchmark.",
        "",
        "## Overall Metrics",
        f"- **Total Samples:** {total}",
        f"- **Raw Classification Accuracy:** {raw_acc * 100:.2f}%",
        f"- **Stabilized Classification Accuracy:** {stab_acc * 100:.2f}%",
        f"- **Hand-Detection Failures (`hands_detected == 0`):** {no_hand_count} ({no_hand_pct:.2f}%)",
        "",
        "## D vs Q Live Confusion",
        f"- **`D` predicted as `Q`:** {d_as_q}",
        f"- **`Q` predicted as `D`:** {q_as_d}",
        "",
        "## Low-Sample Letters (< 5 samples)",
        f"- {', '.join(low_sample_letters) if low_sample_letters else 'None'}",
        "",
        "## Output Files",
        "- `per_letter_metrics.csv`",
        "- `webcam_confusion_matrix.csv`",
    ]
    (out_dir / "WEBCAM_ANALYSIS_REPORT.md").write_text("\n".join(md) + "\n")

    return {
        "total": total,
        "raw_acc": raw_acc,
        "stab_acc": stab_acc,
        "no_hand_count": no_hand_count,
        "d_as_q": d_as_q,
        "q_as_d": q_as_d,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze webcam evaluation CSV")
    parser.add_argument("--input", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    res = analyze_csv(args.input, args.output_dir)
    print(f"Analyzed {res['total']} samples | Raw Acc: {res['raw_acc']*100:.2f}% | Stab Acc: {res['stab_acc']*100:.2f}%")


if __name__ == "__main__":
    main()
