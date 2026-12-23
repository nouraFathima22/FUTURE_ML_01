
import pandas as pd
import numpy as np
import joblib
import sklearn
from pathlib import Path
from collections import deque

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================================
# 1. PATHS AND SETTINGS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "feature_engineering"
OUTPUT_DIR = BASE_DIR / "model_outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

VALIDATION_START = pd.Timestamp("2017-08-01")
SAMPLE_SIZE = 400000
RANDOM_STATE = 42

CATEGORICAL_COLUMNS = [
    "store_nbr",
    "family",
    "city",
    "state",
    "type"
]

LAG_COLUMNS = [
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_rolling_mean_7",
    "sales_rolling_mean_14",
    "sales_rolling_mean_28"
]

print("=" * 70)
print("SALES FORECASTING - MODEL TRAINING AND VALIDATION")
print("=" * 70)

print("Scikit-learn version:", sklearn.__version__)


# ==========================================================
# 2. CHECK LIBRARY VERSION
# ==========================================================

version_parts = tuple(
    int(part) for part in sklearn.__version__.split(".")[:2]
)

if version_parts < (1, 4):
    raise RuntimeError(
        "Please update scikit-learn using: "
        "python -m pip install --upgrade scikit-learn"
    )


# ==========================================================
# 3. LOAD ENGINEERED DATA
# ==========================================================

print("\n1. Loading engineered datasets...")

train = pd.read_csv(
    INPUT_DIR / "engineered_train.csv",
    parse_dates=["date"]
)

feature_columns = pd.read_csv(
    INPUT_DIR / "model_features.csv"
)["feature"].tolist()

print("Training dataset shape:", train.shape)
print("Number of features:", len(feature_columns))


# ==========================================================
# 4. DATA VALIDATION
# ==========================================================

print("\n2. Validating model input...")

if train["sales"].isna().any():
    raise ValueError("Missing target values detected.")

missing_columns = [
    column for column in feature_columns
    if column not in train.columns
]

if missing_columns:
    raise ValueError(f"Missing model features: {missing_columns}")

if (train["sales"] < 0).any():
    raise ValueError("Negative sales values detected.")

print("Model input validation completed.")


# ==========================================================
# 5. CHRONOLOGICAL TRAIN-VALIDATION SPLIT
# ==========================================================

print("\n3. Creating chronological train-validation split...")

training_data = train[
    train["date"] < VALIDATION_START
].copy()

validation_data = train[
    train["date"] >= VALIDATION_START
].copy()

if training_data.empty or validation_data.empty:
    raise ValueError("Training or validation dataset is empty.")

print("Training date range:",
      training_data["date"].min(),
      "to",
      training_data["date"].max())

print("Validation date range:",
      validation_data["date"].min(),
      "to",
      validation_data["date"].max())

print("Training rows:", len(training_data))
print("Validation rows:", len(validation_data))


# ==========================================================
# 6. REMOVE ROWS WITH MISSING TRAINING FEATURES
# ==========================================================

print("\n4. Preparing training features...")

missing_before = training_data[feature_columns].isna().any(axis=1).sum()

training_data = training_data.dropna(
    subset=feature_columns
).copy()

missing_after = training_data[feature_columns].isna().any(axis=1).sum()

print("Rows removed due to missing features:", missing_before)
print("Remaining missing feature rows:", missing_after)
print("Usable training rows:", len(training_data))

if training_data.empty:
    raise ValueError("No usable training rows available.")


# ==========================================================
# 7. LIMIT TRAINING SAMPLE FOR MEMORY EFFICIENCY
# ==========================================================

print("\n5. Preparing training sample...")

if len(training_data) > SAMPLE_SIZE:

    training_sample = training_data.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE
    )

else:
    training_sample = training_data.copy()

print("Selected training rows:", len(training_sample))


# ==========================================================
# 8. PREPARE CATEGORICAL FEATURES
# ==========================================================

print("\n6. Preparing categorical features...")

category_levels = {}

for column in CATEGORICAL_COLUMNS:

    category_levels[column] = (
        train[column].dropna().unique().tolist()
    )

X_train = training_sample[feature_columns].copy()

for column in CATEGORICAL_COLUMNS:

    X_train[column] = pd.Categorical(
        X_train[column],
        categories=category_levels[column]
    )

y_train = np.log1p(training_sample["sales"].to_numpy())

if X_train.isna().any().any():
    raise ValueError(
        "Missing values detected in prepared training features."
    )

print("Categorical features prepared.")
print("Training feature shape:", X_train.shape)


# ==========================================================
# 9. INITIALIZE AND TRAIN MODEL
# ==========================================================

print("\n7. Initializing HistGradientBoosting model...")

model = HistGradientBoostingRegressor(
    loss="squared_error",
    learning_rate=0.08,
    max_iter=120,
    max_leaf_nodes=31,
    min_samples_leaf=30,
    l2_regularization=1.0,
    categorical_features="from_dtype",
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=RANDOM_STATE
)

print("Model training started...")
print("This may take some time.")

model.fit(X_train, y_train)

print("Model training completed.")
print("Iterations used:", model.n_iter_)


# ==========================================================
# 10. PREPARE HISTORY FOR RECURSIVE VALIDATION
# ==========================================================

print("\n8. Preparing historical sales for validation...")

history = {}

for (store_number, family), group in training_data.groupby(
    ["store_nbr", "family"],
    sort=False
):

    history[(store_number, family)] = deque(
        group.sort_values("date")["sales"].tolist(),
        maxlen=28
    )

print("Historical sales prepared for", len(history), "groups.")


# ==========================================================
# 11. RECURSIVE VALIDATION
# ==========================================================

print("\n9. Running recursive validation...")

validation_dates = sorted(
    validation_data["date"].unique()
)

prediction_results = []

for date_number, current_date in enumerate(validation_dates, start=1):

    day_data = validation_data[
        validation_data["date"] == current_date
    ].copy()

    feature_rows = []

    group_keys = []

    for _, row in day_data.iterrows():

        key = (row["store_nbr"], row["family"])

        if key not in history:
            raise ValueError(
                f"Historical sales unavailable for group: {key}"
            )

        previous_sales = list(history[key])

        if len(previous_sales) < 28:
            raise ValueError(
                f"Insufficient historical sales for group: {key}"
            )

        features = row[feature_columns].to_dict()

        # Replace actual lag values with historical values
        features["sales_lag_1"] = previous_sales[-1]
        features["sales_lag_7"] = previous_sales[-7]
        features["sales_lag_14"] = previous_sales[-14]
        features["sales_lag_28"] = previous_sales[-28]

        features["sales_rolling_mean_7"] = np.mean(
            previous_sales[-7:]
        )

        features["sales_rolling_mean_14"] = np.mean(
            previous_sales[-14:]
        )

        features["sales_rolling_mean_28"] = np.mean(
            previous_sales[-28:]
        )

        feature_rows.append(features)
        group_keys.append(key)

    X_day = pd.DataFrame(
        feature_rows,
        columns=feature_columns
    )

    for column in CATEGORICAL_COLUMNS:

        X_day[column] = pd.Categorical(
            X_day[column],
            categories=category_levels[column]
        )

    if X_day.isna().any().any():
        raise ValueError(
            f"Missing validation features on {current_date}"
        )

    log_predictions = model.predict(X_day)

    predictions = np.maximum(
        np.expm1(log_predictions),
        0
    )

    actual_values = day_data["sales"].to_numpy()

    for position, key in enumerate(group_keys):

        predicted_sales = float(predictions[position])

        prediction_results.append({
            "date": current_date,
            "store_nbr": key[0],
            "family": key[1],
            "actual_sales": actual_values[position],
            "predicted_sales": predicted_sales
        })

        # Use predicted sales for the next validation day
        history[key].append(predicted_sales)

    print(
        f"Validation day {date_number}/{len(validation_dates)} "
        f"completed: {pd.Timestamp(current_date).date()}"
    )


# ==========================================================
# 12. CALCULATE MODEL PERFORMANCE
# ==========================================================

print("\n10. Calculating evaluation metrics...")

predictions_df = pd.DataFrame(prediction_results)

y_actual = predictions_df["actual_sales"].to_numpy()
y_predicted = predictions_df["predicted_sales"].to_numpy()

mae = mean_absolute_error(
    y_actual,
    y_predicted
)

rmse = np.sqrt(
    mean_squared_error(y_actual, y_predicted)
)

total_actual = np.sum(y_actual)

wape = (
    np.sum(np.abs(y_actual - y_predicted))
    / total_actual
    * 100
) if total_actual != 0 else np.nan

print("\nMODEL PERFORMANCE")
print("-" * 45)
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"WAPE : {wape:.2f}%")


# ==========================================================
# 13. SAVE MODEL AND PREDICTIONS
# ==========================================================

print("\n11. Saving model and validation predictions...")

joblib.dump(
    model,
    OUTPUT_DIR / "sales_forecasting_model.pkl"
)

predictions_df.to_csv(
    OUTPUT_DIR / "validation_predictions.csv",
    index=False
)

metrics = pd.DataFrame({
    "metric": ["MAE", "RMSE", "WAPE"],
    "value": [mae, rmse, wape]
})

metrics.to_csv(
    OUTPUT_DIR / "model_metrics.csv",
    index=False
)


# ==========================================================
# 14. GENERATE MODEL REPORT
# ==========================================================

print("\n12. Generating model training report...")

with open(
    OUTPUT_DIR / "Model_Training_Report.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("=" * 70 + "\n")
    report.write("SALES FORECASTING MODEL TRAINING REPORT\n")
    report.write("=" * 70 + "\n\n")

    report.write(f"Model: HistGradientBoostingRegressor\n")
    report.write(f"Scikit-learn version: {sklearn.__version__}\n")
    report.write(f"Training rows selected: {len(training_sample)}\n")
    report.write(f"Validation rows: {len(validation_data)}\n")

    report.write(
        f"Training period: {training_data['date'].min()} "
        f"to {training_data['date'].max()}\n"
    )

    report.write(
        f"Validation period: {validation_data['date'].min()} "
        f"to {validation_data['date'].max()}\n\n"
    )

    report.write(f"Iterations used: {model.n_iter_}\n\n")

    report.write("MODEL PERFORMANCE\n")
    report.write(f"MAE: {mae:.4f}\n")
    report.write(f"RMSE: {rmse:.4f}\n")
    report.write(f"WAPE: {wape:.2f}%\n\n")

    report.write("VALIDATION METHOD\n")
    report.write(
        "Chronological validation with recursive predictions.\n"
    )

    report.write(
        "Predicted sales are used to update future lag and "
        "rolling features during validation.\n"
    )

    report.write(
        "\nTraining target is transformed using log1p.\n"
    )

    report.write(
        "Predictions are converted back using expm1.\n"
    )


# ==========================================================
# 15. FINAL STATUS
# ==========================================================

print("\n" + "=" * 70)
print("MODEL TRAINING AND VALIDATION COMPLETED")
print("=" * 70)

print("\nOutput folder:", OUTPUT_DIR)

print("\nGenerated files:")
print("1. sales_forecasting_model.pkl")
print("2. validation_predictions.csv")
print("3. model_metrics.csv")
print("4. Model_Training_Report.txt")

print("\nMAE :", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("WAPE:", round(wape, 2), "%")

print("\nAll model outputs saved successfully.")
