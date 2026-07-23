import pandas as pd

# ------------------------------------------------------------
# File paths
# ------------------------------------------------------------
XGB_FILE = "Forecasts/xgb_rolling_forecast.csv"
GARCH_FILE = "Forecasts/garch_rolling_forecasts.csv"
OUTPUT_FILE = "Forecasts/garch_xgboost_forecasts.csv"

# ------------------------------------------------------------
# Load CSVs
# ------------------------------------------------------------
print("Loading CSV files...")
xgb = pd.read_csv(XGB_FILE)
garch = pd.read_csv(GARCH_FILE)

# ------------------------------------------------------------
# Standardise date column
# ------------------------------------------------------------
xgb["date"] = pd.to_datetime(xgb["date"])
garch["date"] = pd.to_datetime(garch["date"])

# ------------------------------------------------------------
# Add model identifier for XGBoost
# ------------------------------------------------------------
# XGBoost's CSV has no "model" column at all, so we add one.
# GARCH's CSV already has "model" populated (expected values:
# "GARCH", "EGARCH", "GJR_GARCH").
xgb["model"] = "XGBoost"


# ------------------------------------------------------------
# Select columns required by evaluation_suite.py
# ------------------------------------------------------------
required_columns = [
    "date",
    "model",
    "sigma2_forecast",
    "realised_variance",
    "realised_return",
]

missing_xgb = [c for c in required_columns if c not in xgb.columns]
missing_garch = [c for c in required_columns if c not in garch.columns]
if missing_xgb:
    raise ValueError(f"XGBoost CSV missing required columns: {missing_xgb}")
if missing_garch:
    raise ValueError(f"GARCH CSV missing required columns: {missing_garch}")

xgb_clean = xgb[required_columns]
garch_clean = garch[required_columns]

# ------------------------------------------------------------
# Combine into long format
# ------------------------------------------------------------
combined = pd.concat([xgb_clean, garch_clean], ignore_index=True)

combined = combined.sort_values(["date", "model"]).reset_index(drop=True)

# ------------------------------------------------------------
# Sanity check: confirm expected model name strings
# ------------------------------------------------------------
expected_models = {"GARCH", "EGARCH", "GJR_GARCH", "XGBoost"}
found_models = set(combined["model"].unique())
unexpected = found_models - expected_models
if unexpected:
    print(
        f"\nWarning: found model name(s) not in the expected set "
        f"{expected_models}: {unexpected}. Check garch_rolling_forecast.py's "
        f"model-naming convention if this is unintended."
    )

# ------------------------------------------------------------
# Save output
# ------------------------------------------------------------
combined.to_csv(OUTPUT_FILE, index=False)

# ------------------------------------------------------------
# Diagnostics
# ------------------------------------------------------------
print("\nSaved:")
print(OUTPUT_FILE)
print("\nShape:")
print(combined.shape)
print("\nModel counts:")
print(combined["model"].value_counts())
print("\nColumns:")
print(combined.columns.tolist())
print("\nFirst rows:")
print(combined.head(10))