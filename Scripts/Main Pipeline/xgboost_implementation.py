"""
xgb_rolling_forecast.py

Rolling-window XGBoost forecast of FTSE 100 daily squared return X_t^2,
directly comparable to the GARCH-family rolling forecasts produced by
garch_rolling_forecast.py.

--------------------------------------------------------------------------
ALIGNMENT WITH GARCH
--------------------------------------------------------------------------
GARCH produces sigma^2_{t|t-1}: a forecast of the variance at t, made using
only information available up to and including t-1, refit on a trailing
window of N=1250 days, rolled forward one day at a time.

For the comparison to be fair, XGBoost must:
  1. Predict the SAME quantity: X_t^2 (squared return at t), evaluated
     against the SAME realised proxy X_t^2 used for GARCH.
  2. Use ONLY information available up to t-1 to build the feature row
     for predicting t. No feature may incorporate X_t itself.
  3. Use the SAME rolling scheme: refit on trailing N=1250 days, predict
     one day ahead, roll forward by one day, repeat. Same N as GARCH.
  4. Produce predictions over the SAME out-of-sample window (same dates)
     as GARCH, so that the same 4537 out-of-sample steps are compared
     step-for-step and the Diebold-Mariano test is valid.

The feature-target alignment is the single easiest place to silently
leak information. See build_feature_matrix() for exactly how each row
is constructed. The model does NOT see 22 individual lag variables --
it sees 5 individual lags (X_{t-1},...,X_{t-5}, raw and squared) plus
three rolling realised-variance features that summarise (but do not
individually expose) squared returns back to t-22. The maximum
lookback horizon reachable by any feature is 22 trading days, achieved
only through the RV_22 rolling-mean feature; nothing at or after t is
ever used.

--------------------------------------------------------------------------
FEATURE SET (13 features)
--------------------------------------------------------------------------
Lags (10):
    X_{t-1}, ..., X_{t-5}          raw log returns, 5 lags
    X_{t-1}^2, ..., X_{t-5}^2      squared log returns, 5 lags
Rolling realised variance (3):
    RV_5(t-1)  = mean(X_{t-1}^2, ..., X_{t-5}^2)
    RV_10(t-1) = mean(X_{t-1}^2, ..., X_{t-10}^2)
    RV_22(t-1) = mean(X_{t-1}^2, ..., X_{t-22}^2)
    (each computed over the trailing window ENDING at t-1, so RV_5 and
    the 5 squared lags share the same underlying values by construction
    -- this is intentional and standard in HAR-style feature sets: the
    lags give the model the fine-grained recent path, RV_5/10/22 give it
    the smoothed short/medium/~monthly summary.)

Target (1):
    X_t^2   squared log return at t (same proxy as GARCH's
             realised_variance column)

--------------------------------------------------------------------------
INPUT
--------------------------------------------------------------------------
ftse100_data.csv with columns: date, price, log_price, log_return
    -- log_return is already X_t. Do NOT recompute via diff(log(price)).

--------------------------------------------------------------------------
OUTPUT
--------------------------------------------------------------------------
Long-format CSV, one row per out-of-sample day, columns:
    date, sigma2_forecast, realised_variance, realised_return,
    n_estimators
matching the naming convention of garch_rolling_forecast.py's output
(sigma2_forecast is XGBoost's X_t^2 prediction, playing the same role
as GARCH's conditional variance forecast; realised_variance is X_t^2,
the same evaluation proxy used for GARCH; realised_return is X_t).
"""

import pandas as pd
import xgboost as xgb
from pathlib import Path
import time

# --------------------------------------------------------------------------
# Configuration -- keep in alignment with garch_rolling_forecast.py
# --------------------------------------------------------------------------
DATA_PATH = "Data/ftse100_data.csv"
OUTPUT_PATH = "Forecasts/xgb_rolling_forecast.csv"

WINDOW_LENGTH = 1250          # trading days, matches GARCH rolling window N
N_LAGS = 5                     # number of raw + squared lags
RV_WINDOWS = (5, 10, 22)       # rolling realised-variance horizons

XGB_PARAMS = dict(
    objective="reg:squarederror",   # squared error on X_t^2, matches
                                    # GARCH's MSE evaluation directly
    tree_method="hist",             # histogram-based split finding;
                                    # this is xgboost's default from v2.0
                                    # onward, but set explicitly here for
                                    # clarity and reproducibility across
                                    # environments/versions. Materially
                                    # speeds up the ~4537 rolling refits
                                    # without changing the methodology.
    n_estimators=300,               # fixed tree count -- no early stopping.
                                    # GARCH is estimated on the full N=1250
                                    # window, so XGBoost must be too: using
                                    # a held-out validation slice for early
                                    # stopping would mean XGBoost only ever
                                    # trains on ~90% of the window while
                                    # GARCH uses 100%, which is an unfair
                                    # and hard-to-defend asymmetry. 
                                    # n_estimators=300 with the regularisation
                                    # below (shallow trees, subsampling,
                                    # min_child_weight) is chosen to be
                                    # conservative enough that overfitting
                                    # is controlled without needing a
                                    # validation slice at all.
                                    #
                                    # NOTE FOR WRITE-UP: these hyperparameters
                                    # were NOT selected via a tuning/grid
                                    # search -- they are conservative
                                    # defaults chosen by common practice for
                                    # noisy financial forecasting (shallow
                                    # trees, moderate shrinkage, subsampling,
                                    # L2 regularisation). A short sensitivity
                                    # check (e.g. max_depth in {2,3,4}) would 
                                    # strengthen this further.
    max_depth=3,                    # shallow trees: 13 features, avoid
                                    # overfitting on noisy X_t^2 target
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
)


# --------------------------------------------------------------------------
# Feature construction
# --------------------------------------------------------------------------
def build_feature_matrix(log_return: pd.Series) -> pd.DataFrame:
    """
    Build the 13-feature matrix + target aligned so that row t contains:
      - 5 individual lags (raw and squared) reaching back to t-5
      - 3 rolling realised-variance features summarising (not
        individually exposing) squared returns back to t-22
      - target = X_t^2
    The maximum lookback horizon is 22 trading days, reached only via
    the RV_22 rolling-mean feature -- not via 22 individual lag inputs.

    log_return : pd.Series indexed 0..n-1 (or any monotonic index),
                 values = X_t (log returns, already precomputed).

    Returns a DataFrame indexed the same as log_return, with columns
    for all features and 'target'. The first ~22 rows (driven by the
    longest RV window, RV_22) are NaN and must be dropped by the
    caller before slicing rolling-origin windows.
    """
    x = log_return.astype(float)
    x2 = x**2

    df = pd.DataFrame(index=x.index)

    # --- Lags: X_{t-1..t-5} and X_{t-1..t-5}^2 -----------------------
    for lag in range(1, N_LAGS + 1):
        df[f"X_lag{lag}"] = x.shift(lag)
        df[f"X2_lag{lag}"] = x2.shift(lag)

    # --- Rolling realised variance, window ENDING at t-1 -------------
    # shift(1) first so the rolling window never includes X_t, then
    # take the trailing mean of squared returns.
    x2_lagged = x2.shift(1)
    for w in RV_WINDOWS:
        df[f"RV_{w}"] = x2_lagged.rolling(window=w, min_periods=w).mean()

    # --- Target: X_t^2, the same proxy used for GARCH evaluation -----
    df["target"] = x2

    return df


FEATURE_COLS = (
    [f"X_lag{lag}" for lag in range(1, N_LAGS + 1)]
    + [f"X2_lag{lag}" for lag in range(1, N_LAGS + 1)]
    + [f"RV_{w}" for w in RV_WINDOWS]
)
assert len(FEATURE_COLS) == 13, "Feature count drifted from the spec (13)."


# --------------------------------------------------------------------------
# Rolling-window training / forecasting loop
# --------------------------------------------------------------------------
def rolling_xgb_forecast(
    feat_df: pd.DataFrame,
    dates: pd.Series,
    window_length: int = WINDOW_LENGTH,
) -> pd.DataFrame:
    """
    Rolling-origin one-step-ahead XGBoost forecasts of X_t^2.

    At each step, trains on the trailing `window_length` fully-lagged
    rows (all strictly < t), predicts row t, then rolls forward by one
    day. This mirrors the GARCH rolling scheme exactly: same N, same
    step size, same one-day-ahead horizon.

    feat_df must already have NaN rows (insufficient lag history)
    dropped, and must be indexed 0..len-1 contiguously.
    """
    n = len(feat_df)
    results = []

    first_forecast_idx = window_length  # first index with a full
                                        # trailing window available

    total_steps = n - first_forecast_idx
    start_time = time.time()

    for t in range(first_forecast_idx, n):
        train_slice = feat_df.iloc[t - window_length : t]  # rows [t-N, t-1]
        test_row = feat_df.iloc[[t]]                       # row t

        # Train on the FULL trailing window -- no validation carve-out.
        # This keeps the estimation window exactly N=1250 observations,
        # matching GARCH's estimation window one-for-one. (An earlier
        # version held out a trailing slice for early stopping; that
        # meant XGBoost only ever saw ~90% of the window while GARCH
        # used 100%, an avoidable and indefensible asymmetry.)
        X_train = train_slice[FEATURE_COLS].values
        y_train = train_slice["target"].values

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_train, y_train, verbose=False)

        X_test = test_row[FEATURE_COLS].values
        raw_pred = float(model.predict(X_test)[0])
        # Variance forecasts cannot be negative, and if QLIKE is used for
        # evaluation, sigma^2=0 is also problematic (QLIKE involves
        # log(sigma^2) and X_t^2/sigma^2, both undefined or infinite at
        # exactly zero). Floor at a small positive epsilon rather than
        # zero, so sigma^2 > 0 always holds -- standard practice for
        # volatility forecasts feeding into QLIKE.
        pred = max(raw_pred, 1e-4)

        realised_variance = float(test_row["target"].values[0])         # X_t^2
        realised_return = float(test_row["realised_return"].values[0])  # X_t

        results.append(
            dict(
                date=dates.iloc[t],
                sigma2_forecast=pred,
                realised_variance=realised_variance,
                realised_return=realised_return,
                n_estimators=XGB_PARAMS["n_estimators"],
                # number of boosting trees (fixed, no early stopping)
            )
        )

        step = t - first_forecast_idx + 1

        if step % 50 == 0 or step == total_steps:
            elapsed = (time.time() - start_time) / 60
            remaining = elapsed / step * (total_steps - step)

            print(
                f"  step {step}/{total_steps} "
                f"({elapsed:.1f} min elapsed, "
                f"~{remaining:.1f} min remaining)"
            )
    
    elapsed = (time.time() - start_time) / 60
    print(f"\nCompleted in {elapsed:.1f} minutes.")

    return pd.DataFrame(results)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    data_path = Path(DATA_PATH)
    if not data_path.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. This script expects the same "
            f"ftse100_data.csv used by garch_rolling_forecast.py, with "
            f"columns date, price, log_price, log_return."
        )

    raw = pd.read_csv(data_path, parse_dates=["date"])
    raw = raw.sort_values("date").reset_index(drop=True)

    log_return = raw["log_return"] * 100

    feat = build_feature_matrix(log_return)
    feat["date"] = raw["date"]
    # Attach realised_return (X_t) while feat's index still lines up
    # row-for-row with raw/log_return. Simpler and less fragile than
    # matching on date after the fact, and avoids any risk of duplicate
    # or misaligned dates silently breaking the join.
    feat["realised_return"] = log_return.values

    # Drop rows without full lag/RV history (first ~22 rows, driven by
    # RV_22, the longest lookback in RV_WINDOWS).

    usable = feat.dropna(subset=FEATURE_COLS + ["target"]).reset_index(drop=True)
    dates = usable["date"]

    print(f"Usable rows after lag/RV warm-up: {len(usable)}")
    print(f"Rolling window length (N): {WINDOW_LENGTH}")
    n_forecasts = len(usable) - WINDOW_LENGTH
    print(f"Expected number of out-of-sample forecasts: {n_forecasts}")

    if n_forecasts <= 0:
        raise ValueError(
            "Not enough usable rows for even one rolling-window forecast. "
            "Check WINDOW_LENGTH against the length of ftse100_data.csv."
        )

    out = rolling_xgb_forecast(usable, dates, WINDOW_LENGTH)

    out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(out)} forecasts to {OUTPUT_PATH}")
    print(out.head())


if __name__ == "__main__":
    main()