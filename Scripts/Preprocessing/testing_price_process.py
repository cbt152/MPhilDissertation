import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

# --- Load data ---
df = pd.read_csv("Data/ftse100_data.csv", parse_dates=["date"])
df = df.dropna(subset=["price", "log_price", "log_return"])

P = df["price"]
logP = df["log_price"]
X = df["log_return"]

# --- Series and their appropriate regression specification ---
# P_t, log(P_t): trending series -> test against trend-stationary alternative ("ct")
# X_t: expected to fluctuate around a constant mean, no trend -> ("c")
series_spec = {
    "P_t": (P, "ct"),
    "logP_t": (logP, "ct"),
    "X_t": (X, "c"),
}


def run_adf(series, regression):
    result = adfuller(series, autolag="AIC", regression=regression)
    return {"stat": result[0], "lags": result[2], "crit": result[4]}


def run_kpss(series, regression):
    result = kpss(series, regression=regression, nlags="auto")
    return {"stat": result[0], "lags": result[2], "crit": result[3]}


def stars_adf(stat, crit):
    if stat < crit["1%"]:
        return "^{***}"
    elif stat < crit["5%"]:
        return "^{**}"
    elif stat < crit["10%"]:
        return "^{*}"
    return ""


def stars_kpss(stat, crit):
    if stat > crit["1%"]:
        return "^{***}"
    elif stat > crit["5%"]:
        return "^{**}"
    elif stat > crit["10%"]:
        return "^{*}"
    return ""


# --- Run tests ---
adf_results = {name: run_adf(s, spec) for name, (s, spec) in series_spec.items()}
kpss_results = {name: run_kpss(s, spec) for name, (s, spec) in series_spec.items()}


def fmt_adf(res):
    return f"${res['stat']:.3f}{stars_adf(res['stat'], res['crit'])}$"


def fmt_kpss(res):
    return f"${res['stat']:.3f}{stars_kpss(res['stat'], res['crit'])}$"


latex = r"""\begin{table}[htbp]
    \centering
    \begin{tabular}{lccc}
        \toprule
                        & $P_t$ & $\log(P_t)$ & $X_t$ \\
                        & (trend + constant) & (trend + constant) & (constant only) \\
        \midrule
        ADF statistic   & %s & %s & %s \\
        KPSS statistic  & %s & %s & %s \\
        \bottomrule
    \end{tabular}
    \caption[ADF and KPSS stationarity tests]{ADF and KPSS test statistics for $P_t$, $\log(P_t)$, and $X_t$, with
    regression specification for each series shown in parentheses.
    For the ADF test, significance indicates rejection of the
    unit-root null. For the KPSS test, significance indicates rejection of
    the (trend- or level-)stationarity null. ADF lags were
    selected by AIC \citep{Akaike1974A}; KPSS lags followed the automatic selection procedure of
    \citet{Hobijn2004Generalizations}.}
    \label{tab:stationarity_tests}
\end{table}
""" % (
    fmt_adf(adf_results["P_t"]),
    fmt_adf(adf_results["logP_t"]),
    fmt_adf(adf_results["X_t"]),
    fmt_kpss(kpss_results["P_t"]),
    fmt_kpss(kpss_results["logP_t"]),
    fmt_kpss(kpss_results["X_t"])
)

print(latex)

with open("Tables/stationarity_table.tex", "w") as f:
    f.write(latex)

print("Saved to stationarity_table.tex")