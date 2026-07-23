"""
Rolling one-step-ahead volatility forecasts: GARCH(1,1), EGARCH(1,1), GJR-GARCH(1,1).

Purpose
-------
Implements the rolling-window forecasting procedure described in the
Methodology chapter:
  - Fixed window length N (default 1,250 trading days).
  - At each step, fit each of the three GARCH-family specifications on the
    current window, forecast sigma_t^2 one step ahead, record the forecast
    and estimated parameters, then roll the window forward.
  - Student-t innovations throughout (justified by the excess kurtosis
    documented in the Data chapter).

This produces the forecast series {sigma_hat_t^2} for each model, saved to
CSV, which feed into MSE / VaR / ES evaluation and the Diebold-Mariano test
in later scripts.
"""

import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="arch")
# Note: deliberately NOT a blanket `warnings.filterwarnings("ignore")` --
# other warning categories may indicate genuine problems and should surface.

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = "Data/ftse100_data.csv"
OUTPUT_PATH = "Forecasts/garch_rolling_forecasts.csv"

WINDOW_LENGTH = 1250       # N, trading days
STEP_SIZE = 1              # re-estimate every STEP_SIZE trading days
WARMUP_LENGTH = 21         # warm-up period before starting forecasts to ensure alignment with xgboost
DIST = "t"                 # Student-t innovations throughout (see SF3 excess kurtosis)
MEAN_SPEC = "Zero"         # daily FTSE returns have a mean statistically indistinguishable
                           # from zero in economic magnitude (see summary stats); using
                           # mean="Zero" removes a nuisance parameter, following standard
                           # practice in this literature. Note this is a simplifying
                           # assumption -- the Data chapter's Ljung-Box test found a small
                           # but statistically significant amount of linear autocorrelation
                           # in raw returns, which a strict mean="Constant" would partially
                           # accommodate; the practical effect on variance forecasts is
                           # negligible either way.

# Model specifications: (label, vol, extra kwargs for arch_model)
MODEL_SPECS = {
    "GARCH":     dict(vol="GARCH", p=1, o=0, q=1),
    "EGARCH":    dict(vol="EGARCH", p=1, o=1, q=1),
    "GJR_GARCH": dict(vol="GARCH", p=1, o=1, q=1),  # o=1 with vol="GARCH" gives GJR-GARCH in `arch`
}


@dataclass
class StepResult:
    date: pd.Timestamp
    model: str
    converged: bool
    sigma2_forecast: float
    params: dict


def load_returns(path: str) -> pd.Series:
    """Load prices, validate, and return log returns in percent."""
    df = pd.read_csv(path, parse_dates=True, index_col=0)
    price_col = "Close" if "Close" in df.columns else df.columns[0]
    prices = df[price_col].dropna()

    if not np.isfinite(prices).all():
        n_bad = (~np.isfinite(prices)).sum()
        raise ValueError(
            f"Found {n_bad} non-finite price(s) in '{price_col}'. "
            "Fix the data source before running the forecasting loop."
        )
    if (prices <= 0).any():
        raise ValueError("Found non-positive price(s); log returns undefined.")

    log_returns = np.log(prices / prices.shift(1)).dropna() * 100  # percent, as `arch` expects
    return log_returns


def fit_and_forecast(window: pd.Series, vol_kwargs: dict, dist: str, mean_spec: str,
                      starting_values=None):
    """Fit a single GARCH-family model on `window` and return a 1-step-ahead
    variance forecast plus convergence flag, key parameters, and fit diagnostics.

    If `starting_values` is provided (typically the previous window's fitted
    parameters), the optimiser is warm-started from there. Since adjacent
    rolling windows differ by only one observation, the previous window's
    optimum is generally an excellent starting point for the next, and this
    can substantially reduce optimisation time versus fitting from scratch
    at every step (roughly 2x speedup observed in testing at step_size=1).

    Note: `arch` validates starting values against the model's parameter
    constraints before using them. If the previous window's fitted values
    don't satisfy the current window's constraints (more likely at larger
    STEP_SIZE, since the two windows then share less overlap and parameters
    may have drifted further), `arch` emits a StartingValueWarning and
    silently falls back to its own default initialisation -- this is safe
    (no crash, no silently wrong result) but loses the speed benefit for
    that particular fit. The warm-start benefit is therefore most reliable,
    and most worth relying on, at STEP_SIZE=1.
    """
    model = arch_model(window, mean=mean_spec, dist=dist, **vol_kwargs)
    try:
        fit_kwargs = dict(disp="off", show_warning=False)
        if starting_values is not None:
            fit_kwargs["starting_values"] = starting_values
        res = model.fit(**fit_kwargs)
        converged = res.convergence_flag == 0
        fcast = res.forecast(horizon=1, reindex=False)
        sigma2_forecast = fcast.variance.values[-1, 0]
        params = res.params.to_dict()
        diagnostics = {
            "loglikelihood": res.loglikelihood,
            "aic": res.aic,
            "bic": res.bic,
        }
        try:
            diagnostics["n_iterations"] = res.optimization_result.nit
        except AttributeError:
            diagnostics["n_iterations"] = np.nan
        return converged, sigma2_forecast, params, diagnostics, res.params.values
    except Exception as e:
        return False, np.nan, {"error": str(e)}, {}, None


def run_rolling_forecasts(
    log_returns: pd.Series,
    window_length: int = WINDOW_LENGTH,
    step_size: int = STEP_SIZE,
    dist: str = DIST,
    mean_spec: str = MEAN_SPEC,
    model_specs: dict = MODEL_SPECS,
    warm_start: bool = True,
    max_steps: int | None = None,
):
    """Run the full rolling-window forecasting loop across all model specs.

    Returns a long-format DataFrame with one row per (date, model) forecast,
    including the realised proxy (next-day squared return) stored alongside
    each forecast to prevent alignment errors in later evaluation scripts.
    """
    T = len(log_returns)
    if window_length >= T:
        raise ValueError(f"window_length ({window_length}) >= sample size ({T})")

    # Forecast origins: for window [i, i+window_length), forecast the return
    # at index i+window_length (i.e. the day immediately after the window).
    origins = np.arange(WARMUP_LENGTH, T - window_length, step_size)
    if max_steps is not None:
        origins = origins[:max_steps]

    n_steps = len(origins)
    n_models = len(model_specs)
    print(f"Total observations: {T}")
    print(f"Window length: {window_length}, step size: {step_size}, mean spec: {mean_spec}")
    print(
        f"Forecast steps: {n_steps} "
        f"(warm-up offset: {WARMUP_LENGTH} days, "
        f"x {n_models} models = {n_steps*n_models} fits)"
    )
    print(f"Warm-starting: {warm_start}")

    records = []
    convergence_failures = {name: 0 for name in model_specs}
    # Track each model's most recent successful fit, to use as the next
    # window's starting values (warm start).
    last_params = {name: None for name in model_specs}

    start_time = time.time()
    for step_idx, i in enumerate(origins):
        window = log_returns.iloc[i : i + window_length]
        forecast_date = log_returns.index[i + window_length]
        realised_return = log_returns.iloc[i + window_length]
        realised_variance = realised_return ** 2

        for name, vol_kwargs in model_specs.items():
            starting_values = last_params[name] if warm_start else None
            converged, sigma2, params, diagnostics, fitted_values = fit_and_forecast(
                window, vol_kwargs, dist, mean_spec, starting_values=starting_values
            )
            if converged and fitted_values is not None:
                last_params[name] = fitted_values  # warm start for the next window
            if not converged:
                convergence_failures[name] += 1
                # don't propagate a bad warm start from a failed fit
                last_params[name] = None

            records.append(
                {
                    "date": forecast_date,
                    "model": name,
                    "converged": converged,
                    "sigma2_forecast": sigma2,
                    "realised_return": realised_return,
                    "realised_variance": realised_variance,
                    **diagnostics,
                    **{f"param_{k}": v for k, v in params.items() if k != "error"},
                }
            )

        # Lightweight progress / ETA reporting every 250 steps
        if step_idx > 0 and step_idx % 250 == 0:
            elapsed = time.time() - start_time
            rate = elapsed / step_idx
            eta_min = rate * (n_steps - step_idx) / 60
            print(
                f"  step {step_idx}/{n_steps}  "
                f"({elapsed/60:.1f} min elapsed, ~{eta_min:.1f} min remaining)"
            )

    elapsed_total = time.time() - start_time
    print(f"\nCompleted in {elapsed_total/60:.1f} minutes.")
    for name, n_fail in convergence_failures.items():
        rate = n_fail / n_steps if n_steps > 0 else np.nan
        print(f"  {name}: {n_fail}/{n_steps} convergence failures ({rate:.1%})")
        if rate > 0.05:
            print(
                f"    WARNING: >5% convergence failure rate for {name}. "
                "Inspect failed windows before trusting downstream results."
            )

    results_df = pd.DataFrame.from_records(records)
    return results_df


if __name__ == "__main__":
    log_returns = load_returns(DATA_PATH)

    results_df = run_rolling_forecasts(log_returns)

    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved forecasts to {OUTPUT_PATH}")

    # Quick sanity check on the output
    pivot = results_df.pivot(index="date", columns="model", values="sigma2_forecast")
    print("\nForecast summary (sigma^2, in percent^2):")
    print(pivot.describe())