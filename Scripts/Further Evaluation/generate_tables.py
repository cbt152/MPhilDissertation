import pandas as pd
import os
import re

# Model order to match literature review
MODEL_ORDER = ["GARCH", "EGARCH", "GJR_GARCH", "XGBoost"]
_MODEL_RANK = {m: i for i, m in enumerate(MODEL_ORDER)}


def _model_rank(name: str) -> int:
    """Rank a raw model name for sorting"""
    return _MODEL_RANK.get(name, len(MODEL_ORDER))


def sort_by_model(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    """Sort a dataframe by the canonical model order on a single model column."""
    df = df.copy()
    df["_order"] = df[col].map(_model_rank)
    df = df.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)
    return df


def sort_by_model_pair(df: pd.DataFrame, col1: str = "model_1", col2: str = "model_2") -> pd.DataFrame:
    """Sort a dataframe by canonical model order across a pair of model columns."""
    df = df.copy()
    df["_order1"] = df[col1].map(_model_rank)
    df["_order2"] = df[col2].map(_model_rank)
    df = df.sort_values(["_order1", "_order2"], kind="stable").drop(columns=["_order1", "_order2"]).reset_index(drop=True)
    return df


def wrap_table(latex_tabular: str, label: str, short_caption: str, caption: str) -> str:
    return (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        f"\\caption[{short_caption}]{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{latex_tabular}\n"
        "\\end{table}\n"
    )

def restore_math_mode(latex: str) -> str:
    """
    Pandas' escape=True escapes $, _, {, } even inside strings that were meant
    to be LaTeX math mode (e.g. header names like r"$p_{UC}$"). This finds
    escaped-dollar spans (\$...\$) and restores them to proper math mode.
    """
    def _repl(match):
        content = match.group(1)
        content = content.replace(r"\_", "_").replace(r"\{", "{").replace(r"\}", "}")
        return f"${content}$"

    return re.sub(r"\\\$(.*?)\\\$", _repl, latex)


def save_table(df, output_file, label, column_format, short_caption, caption):
    """
    Common LaTeX export function.
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    latex = df.to_latex(
        index=False,
        escape=True,
        column_format=column_format,
    )

    # Restore required LaTeX symbols after escaping.
    # Pandas escapes the literal backslash we inserted before "%" into
    # "\textbackslash{}", then escapes "%" itself into "\%", giving
    # "\textbackslash{}\%" in the raw output — collapse that back to "\%".
    latex = latex.replace(r"\textbackslash{}\%", r"\%")

    # Restore math-mode headers (e.g. "$p_{UC}$") that pandas escaped
    # into literal text ("\$p\_\{UC\}\$").
    latex = restore_math_mode(latex)

    with open(output_file, "w") as f:
        f.write(wrap_table(latex, label, short_caption, caption))

    print(f"Saved: {output_file}")


# ==========================================================
# MSE TABLE
# ==========================================================

def generate_mse_table(
    input_file="Results/mse_table.csv",
    output_file="Tables/mse_table.tex"
):
    df = pd.read_csv(input_file)
    df = sort_by_model(df, "model")

    df = df[["model", "MSE", "RMSE", "MAE", "QLIKE"]].copy()

    df["model"] = df["model"].str.replace("_", "-", regex=False)

    df = df.rename(columns={"model": "Model"})

    for col in ["MSE", "RMSE", "MAE", "QLIKE"]:
        df[col] = df[col].map(lambda x: f"{x:.4f}")

    short_caption = "Point forecast accuracy (MSE and QLIKE)"

    caption = (
        "One-step-ahead volatility forecast accuracy for the GARCH(1,1), "
        "EGARCH(1,1), GJR-GARCH(1,1) and XGBoost models, evaluated against "
        "the squared-return proxy over the full out-of-sample period."
    )

    save_table(df, output_file, "tab:mse", "lrrrr", short_caption, caption)


# ==========================================================
# QLIKE TABLE
# ==========================================================

def generate_qlike_trimmed_table(
    input_file="Results/qlike_trimmed_table.csv",
    output_file="Tables/qlike_trimmed_table.tex"
):
    df = pd.read_csv(input_file)
    df = sort_by_model(df, "model")

    df = df[
        [
            "model",
            "QLIKE_raw",
            "QLIKE_trimmed_top1.0pct",
            "QLIKE_winsorized_top1.0pct",
            "pct_flagged",
        ]
    ].copy()

    df["model"] = df["model"].str.replace("_", "-", regex=False)

    df = df.rename(
        columns={
            "model": "Model",
            "QLIKE_raw": "Raw QLIKE",
            "QLIKE_trimmed_top1.0pct": "Trimmed QLIKE",
            "QLIKE_winsorized_top1.0pct": "Winsorised QLIKE",
            "pct_flagged": "Flagged observations (%)",
        }
    )

    for col in ["Raw QLIKE", "Trimmed QLIKE", "Winsorised QLIKE"]:
        df[col] = df[col].map(lambda x: f"{x:.3f}")

    df["Flagged observations (%)"] = df["Flagged observations (%)"].map(
        lambda x: f"{x:.1f}"
    )

    short_caption = "QLIKE sensitivity to extreme forecast errors"

    caption = (
        "Sensitivity of QLIKE to extreme forecast errors, comparing raw "
        "QLIKE against top-1\\% trimmed and winsorised variants. The "
        "flagged-observations column reports the share of forecasts "
        "excluded or capped under trimming."
    )

    save_table(df, output_file, "tab:qlike_trimmed", "lrrrr", short_caption, caption)


# ==========================================================
# VaR TABLE
# ==========================================================

def generate_var_table(
    input_file="Results/var_backtest_table.csv",
    output_dir="Tables"
):
    df = pd.read_csv(input_file)
    df = sort_by_model(df, "model")

    n_obs_values = df["n_obs"].unique()
    n_obs_note = (
        f"{int(n_obs_values[0]):,}"
        if len(n_obs_values) == 1
        else None  # varies by row — handle separately if this triggers
    )

    for level, level_pct, label_suffix in [(0.95, "95", "95"), (0.99, "99", "99")]:
        level_df = df[df["VaR_level"] == level].copy()

        level_df = level_df[
            [
                "model",
                "n_violations",
                "violation_rate",
                "p_value_uc",
                "p_value_ind",
                "p_value_cc",
            ]
        ].copy()

        level_df["model"] = level_df["model"].str.replace("_", "-", regex=False)

        level_df = level_df.rename(
            columns={
                "model": "Model",
                "n_violations": "Viol.",
                "violation_rate": "Viol. Rate",
                "p_value_uc": r"$p_{UC}$",
                "p_value_ind": r"$p_{Ind}$",
                "p_value_cc": r"$p_{CC}$",
            }
        )

        level_df["Viol. Rate"] = level_df["Viol. Rate"].map(lambda x: f"{100*x:.2f}%")

        for col in [r"$p_{UC}$", r"$p_{Ind}$", r"$p_{CC}$"]:
            level_df[col] = level_df[col].map(lambda x: f"{x:.3f}")

        level_df.columns = [c.replace("%", r"\%") for c in level_df.columns]

        short_caption = f"VaR backtesting results at the {level_pct}\\% level"

        caption = (
            f"VaR backtesting results at the {level_pct}\\% confidence level, "
            "reporting empirical violation rates alongside Kupiec unconditional "
            "coverage ($p_{UC}$), independence ($p_{Ind}$), and Christoffersen "
            "conditional coverage ($p_{CC}$) test p-values."
        )
        if n_obs_note is not None:
            caption += f" Each backtest is based on N = {n_obs_note} out-of-sample observations."

        output_file = f"{output_dir}/var_backtest_table_{label_suffix}.tex"
        save_table(level_df, output_file, f"tab:var_backtest_{label_suffix}", "lrrrrr", short_caption, caption)


# ==========================================================
# ES TABLE
# ==========================================================

def generate_es_table(
    input_file="Results/es_backtest_table.csv",
    output_dir="Tables"
):
    df = pd.read_csv(input_file)
    df = sort_by_model(df, "model")

    def format_p(x):
        return "$<0.001$" if x < 0.001 else f"{x:.3f}"

    for level, level_pct, label_suffix in [(0.95, "95", "95"), (0.99, "99", "99")]:
        level_df = df[df["ES_level"] == level].copy()

        level_df = level_df[
            ["model", "n_violations", "Z1_statistic", "p_value", "reject_5pct"]
        ].copy()

        level_df["model"] = level_df["model"].str.replace("_", "-", regex=False)

        level_df = level_df.rename(
            columns={
                "model": "Model",
                "n_violations": "VaR Violations",
                "Z1_statistic": "$Z_1$ Statistic",
                "p_value": "Bootstrap p-value",
                "reject_5pct": "Reject 5%",
            }
        )

        level_df["$Z_1$ Statistic"] = level_df["$Z_1$ Statistic"].map(lambda x: f"{x:.3f}")
        level_df["Bootstrap p-value"] = level_df["Bootstrap p-value"].map(format_p)
        level_df["Reject 5%"] = level_df["Reject 5%"].map(lambda x: "Yes" if x else "No")

        short_caption = f"ES backtesting results at the {level_pct}\\% level"

        caption = (
            f"Acerbi-Szekely $Z_1$ expected shortfall backtest results at the "
            f"{level_pct}\\% level, based on a parametric bootstrap, with "
            "rejection decisions at the 5\\% significance level."
        )

        output_file = f"{output_dir}/es_backtest_table_{label_suffix}.tex"
        save_table(level_df, output_file, f"tab:es_backtest_{label_suffix}", "lrrrr", short_caption, caption)

# ==========================================================
# DM TABLE
# ==========================================================

def generate_dm_table(
    input_file="Results/dm_test_table.csv",
    output_file="Tables/dm_test_table.tex"
):
    df = pd.read_csv(input_file)
    df = sort_by_model_pair(df, "model_1", "model_2")

    df = df[
        ["model_1", "model_2", "DM_statistic", "p_value", "p_value_holm", "favoured_model"]
    ].copy()

    df = df.rename(
        columns={
            "model_1": "Model 1",
            "model_2": "Model 2",
            "DM_statistic": "DM Statistic",
            "p_value": "p-value",
            "p_value_holm": "Holm-adjusted p-value",
            "favoured_model": "Preferred Model",
        }
    )

    for col in ["Model 1", "Model 2", "Preferred Model"]:
        df[col] = df[col].str.replace("_", "-", regex=False)

    def format_p(x):
        return "$<0.001$" if x < 0.001 else f"{x:.3f}"

    df["DM Statistic"] = df["DM Statistic"].map(lambda x: f"{x:.3f}")
    for col in ["p-value", "Holm-adjusted p-value"]:
        df[col] = df[col].map(format_p)

    short_caption = "Diebold-Mariano tests"

    caption = (
        "Pairwise Diebold-Mariano test statistics comparing forecast "
        "accuracy across models, with Holm-Bonferroni-adjusted p-values "
        "correcting for multiple comparisons."
    )

    save_table(df, output_file, "tab:dm_test", "llrrrr", short_caption, caption)


if __name__ == "__main__":
    generate_mse_table()
    generate_qlike_trimmed_table()
    generate_var_table()
    generate_es_table()
    generate_dm_table()