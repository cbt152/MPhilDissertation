"""
trimmed_qlike.py
-----------------
Companion diagnostic to evaluation.py's compute_mse_table(). Reports QLIKE
under three treatments, per model, side by side:

    1. raw QLIKE       - exactly what evaluation.py already reports
    2. trimmed QLIKE    - drop the top X% of per-observation QLIKE
                          contributions before averaging
    3. winsorized QLIKE - cap (not drop) the top X% of per-observation
                          QLIKE contributions at the Xth percentile value
                          before averaging

Motivation
----------
QLIKE_t = log(sigma2_t) + rv_t / sigma2_t

When sigma2_t is very small relative to rv_t (e.g. a model badly
underpredicts variance right before a realised shock), the rv_t/sigma2_t
term can be enormous for that single observation and dominate the mean
across the whole sample. This script isolates how much of the raw QLIKE
average is attributable to a small number of extreme per-observation
contributions, vs. how the models compare once those are trimmed or capped.

This is a DIAGNOSTIC / ROBUSTNESS CHECK, not a replacement for raw QLIKE.
Report raw QLIKE as the headline number (it is the standard, citable
definition), and use trimmed/winsorized QLIKE alongside it -- e.g. in an
appendix or footnote -- to show the comparison is not purely an artifact
of a handful of outliers.

Usage
-----
    python trimmed_qlike.py --input garch_xgboost_forecasts.csv --outdir Results

Adjust --trim_pct to change how aggressive the trim/winsorize cutoff is
(default 1.0, i.e. the top 1% of per-observation QLIKE contributions
per model are trimmed/capped).
"""
import argparse
import os

import numpy as np
import pandas as pd

COL_DATE = "date"
COL_MODEL = "model"
COL_SIGMA2 = "sigma2_forecast"
COL_RV = "realised_variance"


def per_obs_qlike(sigma2: np.ndarray, rv: np.ndarray) -> np.ndarray:
    """Per-observation QLIKE contribution, floored the same way as evaluation.py."""
    sigma2 = np.maximum(sigma2, 1e-12)
    return np.log(sigma2) + rv / sigma2


def compute_trimmed_qlike_table(df: pd.DataFrame, trim_pct: float) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby(COL_MODEL):
        sigma2 = g[COL_SIGMA2].values
        rv = g[COL_RV].values
        q = per_obs_qlike(sigma2, rv)
        n = len(q)

        raw_qlike = np.mean(q)

        cutoff = np.percentile(q, 100 - trim_pct)
        n_flagged = int(np.sum(q > cutoff))

        # Trimmed: drop flagged observations entirely before averaging
        trimmed_qlike = np.mean(q[q <= cutoff])

        # Winsorized: cap flagged observations at the cutoff value, keep all n
        q_winsorized = np.minimum(q, cutoff)
        winsorized_qlike = np.mean(q_winsorized)

        rows.append({
            "model": model,
            "n_obs": n,
            "QLIKE_raw": raw_qlike,
            f"QLIKE_trimmed_top{trim_pct:.1f}pct": trimmed_qlike,
            f"QLIKE_winsorized_top{trim_pct:.1f}pct": winsorized_qlike,
            "n_obs_flagged": n_flagged,
            "pct_flagged": 100 * n_flagged / n,
            "max_per_obs_qlike": np.max(q),
            "cutoff_value": cutoff,
        })

    return pd.DataFrame(rows).sort_values("QLIKE_raw").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(
        description="Compute trimmed/winsorized QLIKE alongside raw QLIKE per model."
    )
    parser.add_argument(
        "--input",
        default="Forecasts/garch_xgboost_forecasts.csv",
        help="Path to the merged long-format forecast CSV (same input as evaluation.py).",
    )
    parser.add_argument(
        "--outdir",
        default="Results",
        help="Directory to write the output table to.",
    )
    parser.add_argument(
        "--trim_pct",
        type=float,
        default=1.0,
        help="Percentage of highest per-observation QLIKE contributions to trim/cap, per model.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=[COL_DATE])

    required_cols = {COL_DATE, COL_MODEL, COL_SIGMA2, COL_RV}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    table = compute_trimmed_qlike_table(df, args.trim_pct)

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, "qlike_trimmed_table.csv")
    table.to_csv(out_path, index=False)

    print(f"=== QLIKE: raw vs. trimmed/winsorized (top {args.trim_pct}% per model) ===")
    print(table.to_string(index=False))
    print(f"\nSaved to: {out_path}")
    print(
        "\nInterpretation: if trimmed/winsorized QLIKE narrows the gap between "
        "models substantially relative to raw QLIKE, this confirms the raw QLIKE "
        "gap is driven by a small number of large per-observation errors (e.g. "
        "regime-break underpredictions) rather than broadly worse calibration "
        "across the whole sample. If the gap persists even after trimming/"
        "winsorizing, the difference in forecasting quality is more pervasive, "
        "not just outlier-driven."
    )


if __name__ == "__main__":
    main()