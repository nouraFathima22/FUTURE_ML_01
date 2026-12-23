
# ================================================================
# FUTURE INTERNS - MACHINE LEARNING TASK 1
# STEP 05: FINAL SALES FORECASTING
# ================================================================

import os
import joblib
import numpy as np
import pandas as pd

from collections import defaultdict, deque

# ------------------------------------------------
# 1. PATH CONFIGURATION
# ------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURE_DIR = os.path.join(BASE_DIR, "feature_engineering")
CLEANED_DIR = os.path.join(BASE_DIR, "cleaned_data")
MODEL_DIR = os.path.join(BASE_DIR, "model_outputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "forecast_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(FEATURE_DIR, "engineered_train.csv")
TEST_FILE = os.path.join(FEATURE_DIR, "engineered_test.csv")
FEATURE_FILE = os.path.join(FEATURE_DIR, "model_features.csv")
MODEL_FILE = os.path.join(MODEL_DIR, "sales_forecasting_model.pkl")
SAMPLE_FILE = os.path.join(CLEANED_DIR, "sample_submission.csv")

SUBMISSION_FILE = os.path.join(OUTPUT_DIR, "submission.csv")
DETAILED_FILE = os.path.join(OUTPUT_DIR, "test_forecasts_detailed.csv")
REPORT_FILE = os.path.join(OUTPUT_DIR, "Forecasting_Report.txt")

# Actual feature names from feature engineering
LAG_COLUMNS = {
    1: "sales_lag_1",
    7: "sales_lag_7",
    14: "sales_lag_14",
    28: "sales_lag_28"
}

ROLLING_COLUMNS = {
    7: "sales_rolling_mean_7",
    14: "sales_rolling_mean_14",
    28: "sales_rolling_mean_28"
}

CATEGORICAL_COLUMNS = [
    "store_nbr",
    "family",
    "city",
    "state",
    "type"
]

HISTORY_LENGTH = 28


def stop_with_error(message):
    raise ValueError(message)


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ------------------------------------------------
# 2. LOAD FILES
# ------------------------------------------------

print_section("SALES FORECASTING - FINAL PREDICTION")

print("1. Loading required files...")

required_files = [
    TRAIN_FILE,
    TEST_FILE,
    FEATURE_FILE,
    MODEL_FILE,
    SAMPLE_FILE
]

for file_path in required_files:
    if not os.path.exists(file_path):
        stop_with_error(f"File not found: {file_path}")

train = pd.read_csv(TRAIN_FILE, parse_dates=["date"])
test = pd.read_csv(TEST_FILE, parse_dates=["date"])
feature_table = pd.read_csv(FEATURE_FILE)
sample_submission = pd.read_csv(SAMPLE_FILE)

model = joblib.load(MODEL_FILE)

print("All required files loaded successfully.")

# ------------------------------------------------
# 3. INPUT VALIDATION
# ------------------------------------------------

print_section("2. INPUT DATA VALIDATION")

if train.empty or test.empty:
    stop_with_error("Training or test dataset is empty.")

if train["sales"].isna().any():
    stop_with_error("Missing sales values in training dataset.")

if train["date"].isna().any() or test["date"].isna().any():
    stop_with_error("Invalid dates detected.")

if test["id"].duplicated().any():
    stop_with_error("Duplicate test IDs detected.")

if sample_submission["id"].duplicated().any():
    stop_with_error("Duplicate submission IDs detected.")

if set(test["id"]) != set(sample_submission["id"]):
    stop_with_error("Test IDs and sample submission IDs do not match.")

if len(test) != len(sample_submission):
    stop_with_error("Test and submission row counts do not match.")

print("Training rows:", len(train))
print("Test rows:", len(test))
print("Sample submission rows:", len(sample_submission))
print("Input validation completed successfully.")

# ------------------------------------------------
# 4. MODEL FEATURE VALIDATION
# ------------------------------------------------

print_section("3. MODEL FEATURE VALIDATION")

if "feature" not in feature_table.columns:
    stop_with_error("Feature list must contain 'feature' column.")

feature_columns = feature_table["feature"].dropna().tolist()

if len(feature_columns) != len(set(feature_columns)):
    stop_with_error("Duplicate feature names found.")

for column in feature_columns:
    if column not in train.columns:
        stop_with_error(f"Training feature missing: {column}")

    if column not in test.columns:
        stop_with_error(f"Test feature missing: {column}")

for column in CATEGORICAL_COLUMNS:
    if column not in feature_columns:
        stop_with_error(f"Categorical feature missing: {column}")

for column in list(LAG_COLUMNS.values()) + list(ROLLING_COLUMNS.values()):
    if column not in feature_columns:
        stop_with_error(f"Time-series feature missing: {column}")

category_levels = {}

for column in CATEGORICAL_COLUMNS:

    category_levels[column] = sorted(
        train[column].dropna().unique().tolist()
    )

    unknown_values = (
        set(test[column].dropna().unique())
        - set(category_levels[column])
    )

    if unknown_values:
        stop_with_error(
            f"Unknown categories in {column}: {unknown_values}"
        )

print("Total model features:", len(feature_columns))
print("All model features validated successfully.")

# ------------------------------------------------
# 5. PREPARE HISTORICAL SALES
# ------------------------------------------------

print_section("4. PREPARING SALES HISTORY")

train = train.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

history = defaultdict(
    lambda: deque(maxlen=HISTORY_LENGTH)
)

for row in train[
    ["store_nbr", "family", "sales"]
].itertuples(index=False):

    key = (row.store_nbr, row.family)
    history[key].append(float(row.sales))

print("Historical groups:", len(history))
print("Historical sales history prepared.")

# ------------------------------------------------
# 6. PREPARE TEST DATA
# ------------------------------------------------

test = test.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

test_dates = sorted(test["date"].unique())

if len(test_dates) != 16:
    stop_with_error(
        f"Expected 16 forecasting dates, found {len(test_dates)}."
    )

forecast_results = []

# ------------------------------------------------
# 7. RECURSIVE FORECASTING
# ------------------------------------------------

print_section("5. RECURSIVE SALES FORECASTING")

for day_number, forecast_date in enumerate(test_dates, start=1):

    print(
        f"Forecasting day {day_number}/16: "
        f"{pd.Timestamp(forecast_date).date()}"
    )

    daily_data = test[
        test["date"] == forecast_date
    ].copy().reset_index(drop=True)

    daily_features = []

    # Build features using previous actual/predicted sales.
    for _, row in daily_data.iterrows():

        key = (row["store_nbr"], row["family"])
        past_sales = list(history[key])

        if not past_sales:
            stop_with_error(
                f"No historical sales found for {key}"
            )

        features = row[feature_columns].to_dict()

        # Lag features
        for lag, column_name in LAG_COLUMNS.items():

            if len(past_sales) >= lag:
                features[column_name] = past_sales[-lag]
            else:
                stop_with_error(
                    f"Insufficient history for {column_name}, group {key}"
                )

        # Rolling mean features
        for window, column_name in ROLLING_COLUMNS.items():

            if len(past_sales) >= window:
                features[column_name] = float(
                    np.mean(past_sales[-window:])
                )
            else:
                stop_with_error(
                    f"Insufficient history for {column_name}, group {key}"
                )

        daily_features.append(features)

    prediction_data = pd.DataFrame(
        daily_features,
        columns=feature_columns
    )

    # Restore training categorical levels.
    for column in CATEGORICAL_COLUMNS:

        prediction_data[column] = pd.Categorical(
            prediction_data[column],
            categories=category_levels[column]
        )

    numerical_columns = [
        column for column in feature_columns
        if column not in CATEGORICAL_COLUMNS
    ]

    for column in numerical_columns:
        prediction_data[column] = pd.to_numeric(
            prediction_data[column],
            errors="coerce"
        )

    if prediction_data.isna().any().any():

        missing_values = prediction_data.isna().sum()
        missing_values = missing_values[missing_values > 0]

        stop_with_error(
            f"Missing prediction features:\n{missing_values}"
        )

    # Generate predictions.
    predicted_log_sales = model.predict(
        prediction_data[feature_columns]
    )

    predicted_sales = np.expm1(predicted_log_sales)

    predicted_sales = np.clip(
        predicted_sales,
        0,
        None
    )

    if not np.isfinite(predicted_sales).all():
        stop_with_error("Invalid predictions detected.")

    daily_data["predicted_sales"] = predicted_sales

    forecast_results.append(
        daily_data[
            [
                "id",
                "date",
                "store_nbr",
                "family",
                "predicted_sales"
            ]
        ].copy()
    )

    # Update history after completing the entire day's predictions.
    for _, row in daily_data.iterrows():

        key = (row["store_nbr"], row["family"])

        history[key].append(
            float(row["predicted_sales"])
        )

print("\nAll forecasting days completed successfully.")

# ------------------------------------------------
# 8. COMBINE FORECASTS
# ------------------------------------------------

print_section("6. COMBINING FORECAST RESULTS")

forecast_df = pd.concat(
    forecast_results,
    ignore_index=True
)

if len(forecast_df) != len(test):
    stop_with_error("Forecast row count mismatch.")

if forecast_df["id"].duplicated().any():
    stop_with_error("Duplicate forecast IDs detected.")

if forecast_df["predicted_sales"].isna().any():
    stop_with_error("Missing forecast values detected.")

if not np.isfinite(forecast_df["predicted_sales"]).all():
    stop_with_error("Non-finite forecast values detected.")

if (forecast_df["predicted_sales"] < 0).any():
    stop_with_error("Negative forecast values detected.")

# ------------------------------------------------
# 9. CREATE FINAL SUBMISSION
# ------------------------------------------------

print_section("7. CREATING FINAL SUBMISSION")

submission = sample_submission[["id"]].merge(
    forecast_df[["id", "predicted_sales"]],
    on="id",
    how="left",
    validate="one_to_one",
    sort=False
)

submission = submission.rename(
    columns={"predicted_sales": "sales"}
)

if submission["sales"].isna().any():
    stop_with_error("Missing values in final submission.")

if len(submission) != len(sample_submission):
    stop_with_error("Final submission row count mismatch.")

if not submission["id"].equals(sample_submission["id"]):
    stop_with_error("Submission ID order mismatch.")

if not np.isfinite(submission["sales"]).all():
    stop_with_error("Invalid sales predictions.")

if (submission["sales"] < 0).any():
    stop_with_error("Negative sales predictions.")

submission.to_csv(SUBMISSION_FILE, index=False)

forecast_df.to_csv(DETAILED_FILE, index=False)

print("Final submission saved successfully.")

# ------------------------------------------------
# 10. GENERATE REPORT
# ------------------------------------------------

print_section("8. GENERATING FORECASTING REPORT")

report = f"""
SALES AND DEMAND FORECASTING - FINAL REPORT
============================================================

1. MODEL
HistGradientBoostingRegressor

2. FORECASTING METHOD
Recursive Multi-Step Forecasting

3. FORECAST PERIOD
Start Date: {pd.Timestamp(test_dates[0]).date()}
End Date: {pd.Timestamp(test_dates[-1]).date()}
Forecast Days: {len(test_dates)}

4. DATASET DETAILS
Training Rows: {len(train)}
Test Rows: {len(test)}
Forecast Rows: {len(forecast_df)}
Model Features: {len(feature_columns)}

5. FORECAST VALIDATION
Missing Predictions: {forecast_df['predicted_sales'].isna().sum()}
Negative Predictions: {(forecast_df['predicted_sales'] < 0).sum()}
Duplicate Forecast IDs: {forecast_df['id'].duplicated().sum()}
Minimum Predicted Sales: {forecast_df['predicted_sales'].min():.4f}
Maximum Predicted Sales: {forecast_df['predicted_sales'].max():.4f}
Average Predicted Sales: {forecast_df['predicted_sales'].mean():.4f}

6. OUTPUT FILES
submission.csv
test_forecasts_detailed.csv
Forecasting_Report.txt

7. STATUS
Forecast generation and validation completed successfully.

Note:
Actual test-period sales are unavailable.
Therefore, test forecasts cannot be evaluated against actual sales.
"""

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write(report.strip())

# ------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------

print_section("FINAL FORECASTING SUMMARY")

print("Forecast period:",
      pd.Timestamp(test_dates[0]).date(),
      "to",
      pd.Timestamp(test_dates[-1]).date())

print("Total forecast rows:", len(forecast_df))

print("Average predicted sales:",
      round(forecast_df["predicted_sales"].mean(), 4))

print("Minimum predicted sales:",
      round(forecast_df["predicted_sales"].min(), 4))

print("Maximum predicted sales:",
      round(forecast_df["predicted_sales"].max(), 4))

print("\nGenerated files:")
print("1.", SUBMISSION_FILE)
print("2.", DETAILED_FILE)
print("3.", REPORT_FILE)

print_section("STEP 05 COMPLETED SUCCESSFULLY")
