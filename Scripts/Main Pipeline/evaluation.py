"""
evaluation_suite.py
--------------------
Formal evaluation suite for comparing volatility forecasting models
(GARCH(1,1), EGARCH(1,1), GJR-GARCH(1,1), XGBoost) on FTSE 100 daily data.

Implements:
    1. MSE / RMSE / MAE / QLIKE against the squared-return proxy for realised
       variance
    2. Value-at-Risk backtests: Kupiec (unconditional coverage) and
       Christoffersen (independence + conditional coverage)
    3. Expected Shortfall backtest: Acerbi & Szekely (2014) Z1 statistic,
       evaluated via a parametric bootstrap approximation (see note below)
    4. Diebold-Mariano pairwise tests on squared-error loss differentials,
       with a Holm-Bonferroni correction across the family of pairwise tests

Consistent tail assumption across models
-----------------------------------------
VaR and ES both require an assumed innovation distribution. Rather than
using each GARCH-family model's own in-sample likelihood-fitted nu
(param_nu) for some models and a residual-based nu only for models without
a native distributional fit (e.g. XGBoost) - which would apply two
different estimators to nominally the same quantity - this script fits a
single Student-t nu per model using ONE procedure, applied identically to
every model: standardise the out-of-sample residuals
z_t = realised_return_t / sigma_t to unit sample variance, then fit nu by
maximum likelihood at fixed scale=1. This makes the VaR/ES tail-assumption
comparison symmetric across all models, including XGBoost.

ES backtest honesty note
-------------------------
The Acerbi-Szekely (2014) paper's original Test 1 relies on an asymptotic
argument for the null distribution of the Z1 statistic. This script instead
approximates the null distribution via a parametric bootstrap: it simulates
many paths of standardised innovations from each model's OWN fitted
distribution (scaled by that day's own sigma_t forecast), recomputes Z1 on
each simulated path, and compares the observed Z1 to that simulated null.
This is a defensible empirical approximation but is not the paper's exact
procedure, and is accordingly described in written work as a "parametric
bootstrap approximation of the Acerbi-Szekely Z1 test" rather than as the
Acerbi-Szekely test itself.

Input
-----
A long-format CSV (the output of combine_forecasts.py) with, at minimum:
    Date               : forecast date (out-of-sample day t)
    model              : identifier, e.g. 'GARCH', 'EGARCH', 'GJR-GARCH', 'XGBoost'
    sigma2_forecast    : one-step-ahead conditional variance forecast
    realised_variance  : realised variance proxy for day t (squared return)
    realised_return    : realised log return for day t

Output
------
    results/mse_table.csv
    results/var_backtest_table.csv
    results/es_backtest_table.csv
    results/dm_test_table.csv

Usage
-----
    python evaluation_suite.py --input combine_forecasts.csv --outdir results
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
COL_DATE = "date"
COL_MODEL = "model"
COL_SIGMA2 = "sigma2_forecast"
COL_RV = "realised_variance"
COL_RET = "realised_return"
COL_NU = "param_nu"

VAR_LEVELS = [0.95, 0.99]  # confidence levels for VaR/ES backtests


# ===========================================================================
# 1. MSE
# ===========================================================================
def compute_mse_table(df: pd.DataFrame) -> pd.DataFrame:
    """MSE of sigma2_forecast against the realised-variance proxy, per model."""
    rows = []
    for model, g in df.groupby(COL_MODEL):
        sigma2 = np.maximum(g[COL_SIGMA2].values, 1e-12)  # floor to avoid log(0)/div-by-0
        rv = g[COL_RV].values
        err = sigma2 - rv
        mse = np.mean(err ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(err))
        qlike = np.mean(np.log(sigma2) + rv / sigma2)
        rows.append({
            "model": model,
            "n_obs": len(g),
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "QLIKE": qlike,  # standard robustness check alongside MSE
        })
    return pd.DataFrame(rows).sort_values("MSE").reset_index(drop=True)


# ===========================================================================
# 2. VaR forecasts and violations
# ===========================================================================
def fit_residual_nu(df: pd.DataFrame) -> dict:
    """
    Fits a single pooled Student-t degrees-of-freedom parameter per model
    from STANDARDISED residuals z_t = (realised_return_t / sigma_t), where
    z is additionally rescaled to unit sample variance before fitting.

    Applied IDENTICALLY to every model - GARCH, EGARCH, GJR-GARCH, and
    XGBoost alike - using exactly the same estimator. param_nu (e.g. a
    GARCH model's own in-sample likelihood-fitted nu) is deliberately
    ignored here: mixing a likelihood-based nu for GARCH-family models with
    a residual-based nu for XGBoost would use two different estimators for
    the "same" quantity, undermining the claim that models share a
    comparable tail assumption. Using one estimator, applied uniformly,
    makes the VaR/ES comparison symmetric and defensible.

    Why the extra standardisation step matters: fitting
    scipy.stats.t.fit(z, floc=0) estimates nu and scale JOINTLY. If z does
    not already have unit sample variance (out-of-sample sigma_t forecasts
    need not perfectly match the realised spread even under a well-specified
    model), the fitted nu partly absorbs that scale mismatch - an arbitrary
    scale can be matched by many different (nu, scale) pairs. Downstream,
    VaR/ES use the THEORETICAL unit-variance rescaling
    scale = sqrt((nu-2)/nu), which is only consistent with a nu fitted under
    a unit-variance constraint. Standardising z by its own sample std before
    fitting (then fitting nu only, at fixed scale=1) removes this
    inconsistency.

    Falls back to Normal (returns NaN, handled downstream) if the MLE is
    numerically unstable or the fitted nu implies infinite variance (nu<=2).
    """
    fitted_nu = {}
    for model, g in df.groupby(COL_MODEL):
        sigma_t = np.sqrt(np.maximum(g[COL_SIGMA2].values, 1e-12))
        z = g[COL_RET].values / sigma_t
        z = z[np.isfinite(z)]
        z = z / np.std(z, ddof=0)  # standardise to unit sample variance first

        try:
            # fit nu only, at fixed loc=0 and fixed scale=1, so the fitted nu
            # is directly consistent with the unit-variance Student-t used
            # for VaR/ES downstream (scale = sqrt((nu-2)/nu) applied there)
            nu_hat, _loc, _scale = stats.t.fit(z, floc=0, fscale=1)
            if not np.isfinite(nu_hat) or nu_hat <= 2:
                fitted_nu[model] = np.nan
            else:
                fitted_nu[model] = nu_hat
        except Exception:
            fitted_nu[model] = np.nan

    return fitted_nu


def apply_fitted_nu(df: pd.DataFrame, fitted_nu: dict) -> pd.DataFrame:
    """
    Assigns the residual-fitted nu to every model. See fit_residual_nu docstring.
    Using one estimator uniformly across all models (rather than a GARCH
    likelihood-based nu for some models and a residual-based nu for others)
    is what makes the VaR/ES tail-assumption comparison symmetric.
    """
    df = df.copy()
    df[COL_NU] = np.nan  # drop any existing param_nu; it is not used downstream

    for model, nu_val in fitted_nu.items():
        mask = df[COL_MODEL] == model
        df.loc[mask, COL_NU] = nu_val

    return df


def student_t_quantile(alpha: float, nu: float) -> float:
    """Standardised (unit-variance) Student-t quantile at tail probability alpha."""
    if nu is None or np.isnan(nu) or nu <= 2:
        # fall back to Normal quantile if nu is unavailable or too small
        # for a finite variance (nu must be > 2)
        return stats.norm.ppf(alpha)
    t_q = stats.t.ppf(alpha, df=nu)
    scale = np.sqrt((nu - 2) / nu)  # rescale to unit variance
    return t_q * scale


def compute_var_forecasts(df: pd.DataFrame, level: float) -> pd.Series:
    """
    One-step-ahead VaR forecast for a long-only position (left tail),
    VaR_t = -sigma_t * q_alpha, where q_alpha is the left-tail quantile
    of the standardised Student-t (or Normal) innovation distribution.

    Assumes zero conditional mean (mean="Zero").
    """
    alpha = 1 - level
    sigma_t = np.sqrt(df[COL_SIGMA2].values)
    if COL_NU in df.columns:
        nu_vals = df[COL_NU].values
    else:
        nu_vals = np.full(len(df), np.nan)

    q = np.array([student_t_quantile(alpha, nu) for nu in nu_vals])
    var_forecast = -sigma_t * q  # positive number = loss threshold
    return pd.Series(var_forecast, index=df.index)


def compute_es_forecasts(df: pd.DataFrame, level: float) -> pd.Series:
    """
    One-step-ahead ES forecast (expected loss beyond VaR) under the
    standardised Student-t (or Normal) innovation distribution.
    """
    alpha = 1 - level
    sigma_t = np.sqrt(df[COL_SIGMA2].values)
    if COL_NU in df.columns:
        nu_vals = df[COL_NU].values
    else:
        nu_vals = np.full(len(df), np.nan)

    es_std = np.array([student_t_es(alpha, nu) for nu in nu_vals])
    es_forecast = sigma_t * es_std
    return pd.Series(es_forecast, index=df.index)


def student_t_es(alpha: float, nu: float) -> float:
    """
    Expected Shortfall of a standardised (unit-variance) Student-t at
    tail probability alpha, i.e. E[-X | X < -VaR] for X ~ std-t(nu).
    Falls back to the Normal ES if nu is unavailable.
    """
    if nu is None or np.isnan(nu) or nu <= 2:
        phi_q = stats.norm.pdf(stats.norm.ppf(alpha))
        return phi_q / alpha

    t_q = stats.t.ppf(alpha, df=nu)
    scale = np.sqrt((nu - 2) / nu)
    pdf_q = stats.t.pdf(t_q, df=nu)
    # closed-form ES for standard Student-t (McNeil, Frey & Embrechts, 2015)
    es_std_t = pdf_q * (nu + t_q ** 2) / (alpha * (nu - 1))
    return es_std_t * scale


# ===========================================================================
# 3. VaR backtests: Kupiec (1995) and Christoffersen (1998)
# ===========================================================================
def kupiec_test(violations: np.ndarray, alpha: float) -> dict:
    """
    Kupiec (1995) unconditional coverage test.
    H0: observed violation rate equals alpha (the nominal exceedance rate).
    """
    n = len(violations)
    x = int(violations.sum())  # number of violations
    pi_hat = x / n if n > 0 else np.nan

    if x == 0:
        # avoid log(0): likelihood ratio degenerates to a boundary case
        lr_uc = -2 * n * np.log(1 - alpha)
    elif x == n:
        lr_uc = -2 * n * np.log(alpha)
    else:
        ll_null = x * np.log(alpha) + (n - x) * np.log(1 - alpha)
        ll_alt = x * np.log(pi_hat) + (n - x) * np.log(1 - pi_hat)
        lr_uc = -2 * (ll_null - ll_alt)

    p_value = 1 - stats.chi2.cdf(lr_uc, df=1)
    return {
        "n_obs": n,
        "n_violations": x,
        "violation_rate": pi_hat,
        "nominal_rate": alpha,
        "LR_uc": lr_uc,
        "p_value_uc": p_value,
        "reject_5pct": p_value < 0.05,
    }


def christoffersen_test(violations: np.ndarray, alpha: float) -> dict:
    """
    Christoffersen (1998) independence test and joint conditional coverage
    test. Tests whether violations are independently distributed over time
    (no clustering), and jointly whether coverage is correct AND independent.
    """
    n = len(violations)
    v = violations.astype(int)

    # transition counts: n_ij = number of days going from state i to state j
    n00 = n01 = n10 = n11 = 0
    for t in range(1, n):
        prev, curr = v[t - 1], v[t]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        elif prev == 1 and curr == 1:
            n11 += 1

    # transition probabilities
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11) if (n00 + n01 + n10 + n11) > 0 else 0.0

    def _log_term(p, k, m):
        # k = successes, m = trials; guards against 0*log(0)
        if m == 0:
            return 0.0
        terms = 0.0
        if k > 0:
            terms += k * np.log(p) if p > 0 else -np.inf
        if (m - k) > 0:
            terms += (m - k) * np.log(1 - p) if (1 - p) > 0 else -np.inf
        return terms

    ll_restricted = _log_term(pi, n01, n00 + n01) + _log_term(pi, n11, n10 + n11)
    ll_unrestricted = _log_term(pi01, n01, n00 + n01) + _log_term(pi11, n11, n10 + n11)

    lr_ind = -2 * (ll_restricted - ll_unrestricted)
    lr_ind = max(lr_ind, 0.0)  # numerical guard
    p_value_ind = 1 - stats.chi2.cdf(lr_ind, df=1)

    # joint conditional coverage = LR_uc + LR_ind, df=2
    kupiec_result = kupiec_test(violations, alpha)
    lr_cc = kupiec_result["LR_uc"] + lr_ind
    p_value_cc = 1 - stats.chi2.cdf(lr_cc, df=2)

    return {
        "LR_ind": lr_ind,
        "p_value_ind": p_value_ind,
        "reject_ind_5pct": p_value_ind < 0.05,
        "LR_cc": lr_cc,
        "p_value_cc": p_value_cc,
        "reject_cc_5pct": p_value_cc < 0.05,
    }


def run_var_backtests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby(COL_MODEL):
        g = g.sort_values(COL_DATE).reset_index(drop=True)
        losses = -g[COL_RET].values  # positive number = a loss

        for level in VAR_LEVELS:
            alpha = 1 - level
            var_fc = compute_var_forecasts(g, level).values
            violations = (losses > var_fc).astype(int)

            kupiec_res = kupiec_test(violations, alpha)
            christ_res = christoffersen_test(violations, alpha)

            row = {"model": model, "VaR_level": level, "alpha": alpha}
            row.update(kupiec_res)
            row.update(christ_res)
            rows.append(row)

    return pd.DataFrame(rows)


# ===========================================================================
# 4. ES backtest: Acerbi & Szekely (2014) Z1 statistic, parametric bootstrap
# ===========================================================================
def acerbi_szekely_test(
    losses: np.ndarray,
    sigma_t: np.ndarray,
    nu_vals: np.ndarray,
    var_fc: np.ndarray,
    es_fc: np.ndarray,
    alpha: float,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict:
    """
    Acerbi & Szekely (2014) Test 1 (Z1 statistic), evaluated via a
    PARAMETRIC bootstrap approximation (not the asymptotic/analytic
    procedure in the original paper).

    Z1 = (1 / (n * alpha)) * sum_t [ I_t * losses_t / ES_t ] + 1

    where I_t is the VaR violation indicator and losses_t = -return_t is a
    POSITIVE-magnitude loss (note this differs in sign from Acerbi-Szekely's
    own Xt, which is a signed P&L; ESα,t is likewise a positive magnitude
    here, consistent with Definition 4.2). Under H0, this statistic is
    centred near +2 rather than 0, since E[losses_t/ES_t | violation] ≈ 1
    under correct calibration, before the "+1" term is added.

    Null distribution: for each bootstrap replication, simulate a full path
    of standardised innovations from the MODEL'S OWN fitted distribution
    (Student-t with the model's nu, or Normal where nu is unavailable),
    scale each day by that day's own sigma_t forecast, recompute simulated
    losses, VaR violations, and the resulting Z1 statistic. This holds the
    forecasted sigma_t and the assumed innovation law fixed at the model's
    own specification and asks: if the model were exactly correct, what
    would the sampling distribution of Z1 look like? This is closer to the
    spirit of Acerbi-Szekely's own simulation-based validation than
    resampling the empirical violation ratios, but should still be reported
    as a parametric bootstrap approximation rather than the paper's exact
    (asymptotic) test.

    The reported p-value is ONE-SIDED: p = P(Z1_sim >= Z1_observed). Under
    our positive-magnitude convention, ES is understated (tail risk
    underestimated) when realised losses exceed the ES forecast on
    violation days, which pushes Z1 significantly ABOVE its ~+2 baseline
    (the sign of this test is therefore reversed relative to Acerbi and
    Szekely's own signed-Xt formulation, where understatement instead
    drives their Z1 below zero). Only the right tail of the bootstrap null
    distribution is used to judge significance. A model that overstates ES
    (conservative) will simply fail to reject, which is the intended
    asymmetry for a risk-management backtest.
    """
    n = len(losses)
    violations = (losses > var_fc).astype(int)
    n_violations = int(violations.sum())

    if n_violations == 0:
        return {
            "n_violations": 0,
            "Z1_statistic": np.nan,
            "p_value": np.nan,
            "reject_5pct": False,
            "note": "No VaR violations observed; ES backtest undefined.",
        }

    z1 = np.sum(violations * losses / es_fc) / (n * alpha) + 1

    rng = np.random.default_rng(seed)

    # Precompute, once, which days use Normal vs Student-t innovations and
    # the corresponding unit-variance rescaling factors - avoids recomputing
    # sqrt((nu-2)/nu) on every one of n_bootstrap replications.
    use_normal = np.isnan(nu_vals) | (nu_vals <= 2)
    unique_nu = np.unique(nu_vals[~use_normal]) if (~use_normal).any() else np.array([])
    nu_scale = {nu_val: np.sqrt((nu_val - 2) / nu_val) for nu_val in unique_nu}

    # Draw all n_bootstrap replications at once: shape (n_bootstrap, n)
    z_sim = np.empty((n_bootstrap, n))
    if use_normal.any():
        z_sim[:, use_normal] = rng.standard_normal((n_bootstrap, use_normal.sum()))
    for nu_val in unique_nu:
        mask = (~use_normal) & (nu_vals == nu_val)
        if mask.any():
            raw_t = rng.standard_t(df=nu_val, size=(n_bootstrap, mask.sum()))
            z_sim[:, mask] = raw_t * nu_scale[nu_val]

    sim_losses = -sigma_t[np.newaxis, :] * z_sim  # (n_bootstrap, n), model's own law
    sim_violations = (sim_losses > var_fc[np.newaxis, :]).astype(int)
    n_sim_v = sim_violations.sum(axis=1)  # (n_bootstrap,)

    sim_ratio_sum = np.sum(sim_violations * sim_losses / es_fc[np.newaxis, :], axis=1)
    boot_stats = np.where(
        n_sim_v == 0,
        -1.0,  # matches the Z1 floor when no violations occur in that replication
        sim_ratio_sum / (n * alpha) + 1,
    )

    p_value = np.mean(boot_stats >= z1)  # one-sided: reject if Z1 too large (positive-magnitude convention)

    return {
        "n_violations": n_violations,
        "Z1_statistic": z1,
        "p_value": p_value,
        "reject_5pct": p_value < 0.05,
    }


def run_es_backtests(df: pd.DataFrame, n_bootstrap: int = 10_000) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby(COL_MODEL):
        g = g.sort_values(COL_DATE).reset_index(drop=True)
        losses = -g[COL_RET].values
        sigma_t = np.sqrt(np.maximum(g[COL_SIGMA2].values, 1e-12))
        nu_vals = g[COL_NU].values if COL_NU in g.columns else np.full(len(g), np.nan)

        for level in VAR_LEVELS:
            alpha = 1 - level
            var_fc = compute_var_forecasts(g, level).values
            es_fc = compute_es_forecasts(g, level).values

            res = acerbi_szekely_test(
                losses, sigma_t, nu_vals, var_fc, es_fc, alpha, n_bootstrap=n_bootstrap
            )
            row = {"model": model, "ES_level": level, "alpha": alpha}
            row.update(res)
            rows.append(row)

    return pd.DataFrame(rows)


# ===========================================================================
# 5. Diebold-Mariano test
# ===========================================================================
def diebold_mariano_test(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
    loss: str = "squared",
) -> dict:
    """
    Diebold & Mariano (1995) test for equal predictive accuracy, with the
    Harvey, Leybourne & Newbold (1997) small-sample correction.

    e1, e2 : forecast errors (sigma2_forecast - realised_variance) for
             model 1 and model 2, aligned on the same out-of-sample dates.
    h      : forecast horizon (1 for one-step-ahead).
    loss   : 'squared' -> squared-error loss differential
             'absolute' -> absolute-error loss differential

    H0: E[d_t] = 0, i.e. equal expected loss between the two models.
    Negative DM statistic => model 1 has lower loss (more accurate).
    """
    if loss == "squared":
        d = e1 ** 2 - e2 ** 2
    elif loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("loss must be 'squared' or 'absolute'")

    n = len(d)
    d_mean = np.mean(d)

    # Newey-West long-run variance estimate with h-1 lags
    gamma0 = np.var(d, ddof=0)
    lrv = gamma0
    for lag in range(1, h):
        gamma_lag = np.mean((d[lag:] - d_mean) * (d[:-lag] - d_mean))
        lrv += 2 * (1 - lag / h) * gamma_lag

    dm_stat = d_mean / np.sqrt(lrv / n)

    # Harvey-Leybourne-Newbold small-sample correction
    hln_factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat_corrected = dm_stat * hln_factor

    p_value = 2 * (1 - stats.t.cdf(np.abs(dm_stat_corrected), df=n - 1))

    return {
        "n_obs": n,
        "mean_loss_diff": d_mean,
        "DM_statistic": dm_stat_corrected,
        "p_value": p_value,
        "significant_5pct": p_value < 0.05,
        "favoured_model": "model_1" if (dm_stat_corrected < 0 and p_value < 0.05)
        else ("model_2" if (dm_stat_corrected > 0 and p_value < 0.05) else "no_difference"),
    }


def apply_holm_bonferroni(df: pd.DataFrame, p_col: str = "p_value") -> pd.DataFrame:
    """
    Holm-Bonferroni step-down correction for a family of pairwise p-values.
    Adds 'p_value_holm' and 'significant_5pct_holm' columns. Guards against
    the family-wise error rate inflation that arises from running multiple
    pairwise DM tests (here, 6 tests across 4 models).
    """
    df = df.copy()
    m = len(df)
    order = np.argsort(df[p_col].values)
    ranks = np.empty(m, dtype=int)
    ranks[order] = np.arange(m)

    sorted_p = df[p_col].values[order]
    adjusted = np.empty(m)
    running_max = 0.0
    for i, p in enumerate(sorted_p):
        val = min((m - i) * p, 1.0)
        running_max = max(running_max, val)  # enforce monotonicity (step-down)
        adjusted[i] = running_max

    holm_p = np.empty(m)
    holm_p[order] = adjusted

    df["p_value_holm"] = holm_p
    df["significant_5pct_holm"] = df["p_value_holm"] < 0.05
    return df


def run_dm_tests(df: pd.DataFrame, loss: str = "squared") -> pd.DataFrame:
    """Runs pairwise DM tests across all models, aligned on common dates."""
    models = sorted(df[COL_MODEL].unique())
    wide_err = {}
    for model in models:
        g = df[df[COL_MODEL] == model].sort_values(COL_DATE).set_index(COL_DATE)
        if not g.index.is_unique:
            raise ValueError(
                f"Duplicate forecast dates found for model '{model}'. "
                f"Each model must have exactly one forecast per out-of-sample date."
            )
        wide_err[model] = g[COL_SIGMA2] - g[COL_RV]

    err_df = pd.DataFrame(wide_err).dropna()  # align on common out-of-sample dates

    n_before = max(len(s) for s in wide_err.values())
    n_after = len(err_df)
    if n_after == 0:
        raise ValueError(
            "No overlapping out-of-sample dates found across models after alignment. "
            "Check that all models were forecast over the same date range."
        )
    if n_after < n_before:
        dropped = n_before - n_after
        print(
            f"Warning: {dropped} date(s) dropped when aligning models for the DM test "
            f"(some models are missing forecasts on those dates). "
            f"Proceeding with {n_after} common out-of-sample observations."
        )
    assert err_df.index.is_unique, "Aligned DM date index is not unique after merge."

    rows = []
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            res = diebold_mariano_test(err_df[m1].values, err_df[m2].values, h=1, loss=loss)
            row = {"model_1": m1, "model_2": m2, "loss_type": loss}
            row.update(res)
            row["favoured_model"] = (
                m1 if row["favoured_model"] == "model_1"
                else (m2 if row["favoured_model"] == "model_2" else "no_difference")
            )
            rows.append(row)

    dm_df = pd.DataFrame(rows)

    # Holm-Bonferroni correction across the family of pairwise p-values
    dm_df = apply_holm_bonferroni(dm_df, p_col="p_value")

    return dm_df


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="Formal evaluation suite for volatility forecasts.")
    parser.add_argument(
        "--input",
        default="Forecasts/garch_xgboost_forecasts.csv",
        help="Path to long-format forecast CSV.",
    )
    parser.add_argument("--outdir", default="Results", help="Directory to write output tables.")
    parser.add_argument("--n_bootstrap", type=int, default=10_000, help="Bootstrap reps for ES backtest.")
    parser.add_argument("--dm_loss", default="squared", choices=["squared", "absolute"],
                         help="Loss differential type for the Diebold-Mariano test.")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.input, parse_dates=[COL_DATE])
    required_cols = {COL_DATE, COL_MODEL, COL_SIGMA2, COL_RV, COL_RET}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    print(f"Loaded {len(df)} rows across models: {sorted(df[COL_MODEL].unique())}")

    # Fit a residual-based Student-t nu per model (fills in where param_nu is
    # missing/invalid, e.g. for XGBoost) so all models share a comparable
    # tail assumption for the VaR/ES comparison.
    fitted_nu = fit_residual_nu(df)
    print("\nFitted Student-t nu per model (residual MLE, standardised first; "
          "applied uniformly to all models, overriding any param_nu column):")
    for model, nu_val in fitted_nu.items():
        print(f"  {model}: nu = {nu_val:.3f}" if np.isfinite(nu_val) else f"  {model}: nu = NaN (falls back to Normal)")
    df = apply_fitted_nu(df, fitted_nu)

    # 1. MSE
    mse_table = compute_mse_table(df)
    mse_table.to_csv(os.path.join(args.outdir, "mse_table.csv"), index=False)
    print("\n=== MSE / RMSE / MAE / QLIKE ===")
    print(mse_table.to_string(index=False))

    # 2. VaR backtests
    var_table = run_var_backtests(df)
    var_table.to_csv(os.path.join(args.outdir, "var_backtest_table.csv"), index=False)
    print("\n=== VaR backtests (Kupiec + Christoffersen) ===")
    print(var_table.to_string(index=False))

    # 3. ES backtest
    es_table = run_es_backtests(df, n_bootstrap=args.n_bootstrap)
    es_table.to_csv(os.path.join(args.outdir, "es_backtest_table.csv"), index=False)
    print("\n=== ES backtest (Acerbi-Szekely Z1, parametric bootstrap approximation) ===")
    print(es_table.to_string(index=False))

    # 4. DM tests
    dm_table = run_dm_tests(df, loss=args.dm_loss)
    dm_table.to_csv(os.path.join(args.outdir, "dm_test_table.csv"), index=False)
    print("\n=== Diebold-Mariano pairwise tests (with Holm-Bonferroni correction) ===")
    print(dm_table.to_string(index=False))

    print(f"\nAll tables written to: {args.outdir}/")


if __name__ == "__main__":
    main()