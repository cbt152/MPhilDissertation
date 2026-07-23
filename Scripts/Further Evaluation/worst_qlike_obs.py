"""
worst_qlike_obs.py
--------------------
Pulls the single observation with the highest per-observation QLIKE
contribution for a given model (default: XGBoost), and prints its date,
sigma2_forecast, and realised_variance, so it can be cited directly in
the dissertation write-up (e.g. "XGBoost's single worst forecast, on
[date], predicted variance of X while realised variance was Y").

Usage
-----
    python worst_qlike_obs.py --input garch_xgboost_forecasts.csv --model XGBoost --top_n 5
"""
import argparse

import numpy as np
import pandas as pd

COL_DATE = "date"
COL_MODEL = "model"
COL_SIGMA2 = "sigma2_forecast"
COL_RV = "realised_variance"
COL_RET = "realised_return"


def per_obs_qlike(sigma2: np.ndarray, rv: np.ndarray) -> np.ndarray:
    sigma2 = np.maximum(sigma2, 1e-12)
    return np.log(sigma2) + rv / sigma2


def main():
    parser = argparse.ArgumentParser(
        description="Identify the worst per-observation QLIKE contributions for a model."
    )
    parser.add_argument(
        "--input",
        default="Forecasts/garch_xgboost_forecasts.csv",
        help="Path to the merged long-format forecast CSV.",
    )
    parser.add_argument(
        "--model",
        default="XGBoost",
        help="Model name to inspect (must match a value in the 'model' column).",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=5,
        help="Number of worst observations to display.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=[COL_DATE])

    required_cols = {COL_DATE, COL_MODEL, COL_SIGMA2, COL_RV}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    g = df[df[COL_MODEL] == args.model].copy()
    if len(g) == 0:
        raise ValueError(
            f"No rows found for model='{args.model}'. "
            f"Available models: {sorted(df[COL_MODEL].unique())}"
        )

    g["qlike_obs"] = per_obs_qlike(g[COL_SIGMA2].values, g[COL_RV].values)
    g = g.sort_values("qlike_obs", ascending=False)

    cols_to_show = [COL_DATE, "qlike_obs", COL_SIGMA2, COL_RV]
    if COL_RET in g.columns:
        cols_to_show.append(COL_RET)

    print(f"=== Top {args.top_n} worst per-observation QLIKE contributions: {args.model} ===\n")
    top = g[cols_to_show].head(args.top_n).reset_index(drop=True)
    top[COL_DATE] = top[COL_DATE].dt.strftime("%Y-%m-%d")
    print(top.to_string(index=False))

    worst = top.iloc[0]
    ratio = worst[COL_RV] / worst[COL_SIGMA2]
    print(
        f"\nSingle worst observation: on {worst[COL_DATE]}, {args.model} predicted "
        f"sigma2_forecast = {worst[COL_SIGMA2]:.6f} while realised_variance = "
        f"{worst[COL_RV]:.6f} -- realised variance was {ratio:,.1f}x the forecast."
    )


if __name__ == "__main__":
    main()