
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================================
# 1. PATH SETUP
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "cleaned_data"
OUTPUT_DIR = BASE_DIR / "feature_engineering"

OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("SALES FORECASTING - CORRECTED FEATURE ENGINEERING")
print("=" * 70)


# ==========================================================
# 2. LOAD DATASETS
# ==========================================================

print("\n1. Loading datasets...")

train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"])
test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"])
stores = pd.read_csv(DATA_DIR / "stores.csv")
oil = pd.read_csv(DATA_DIR / "oil.csv", parse_dates=["date"])
holidays = pd.read_csv(
    DATA_DIR / "holidays_events.csv",
    parse_dates=["date"]
)

print("All required datasets loaded successfully.")


# ==========================================================
# 3. BASIC DATA VALIDATION
# ==========================================================

print("\n2. Checking input datasets...")

required_train_columns = {
    "id", "date", "store_nbr", "family", "sales", "onpromotion"
}

required_test_columns = {
    "id", "date", "store_nbr", "family", "onpromotion"
}

if not required_train_columns.issubset(train.columns):
    raise ValueError("Required columns missing in train.csv")

if not required_test_columns.issubset(test.columns):
    raise ValueError("Required columns missing in test.csv")

if train["sales"].isna().any():
    raise ValueError("Training target contains missing sales values.")

if train.duplicated(
    subset=["date", "store_nbr", "family"]
).any():
    raise ValueError("Duplicate train date-store-family combinations.")

if test.duplicated(
    subset=["date", "store_nbr", "family"]
).any():
    raise ValueError("Duplicate test date-store-family combinations.")

if not train["id"].is_unique or not test["id"].is_unique:
    raise ValueError("Duplicate IDs detected.")

print("Input validation completed.")


# ==========================================================
# 4. COMBINE TRAIN AND TEST
# ==========================================================

print("\n3. Combining train and test datasets...")

train["dataset_type"] = "train"
test["dataset_type"] = "test"
test["sales"] = np.nan

data = pd.concat([train, test], ignore_index=True)

data = data.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

print("Combined dataset shape:", data.shape)


# ==========================================================
# 5. DATE-BASED FEATURES
# ==========================================================

print("\n4. Creating date-based features...")

data["year"] = data["date"].dt.year
data["month"] = data["date"].dt.month
data["day"] = data["date"].dt.day
data["day_of_week"] = data["date"].dt.dayofweek
data["day_of_year"] = data["date"].dt.dayofyear

data["week_of_year"] = (
    data["date"].dt.isocalendar().week.astype("int16")
)

data["quarter"] = data["date"].dt.quarter

data["is_weekend"] = (
    data["day_of_week"] >= 5
).astype("int8")

data["is_month_start"] = (
    data["date"].dt.is_month_start
).astype("int8")

data["is_month_end"] = (
    data["date"].dt.is_month_end
).astype("int8")

print("Date-based features created.")


# ==========================================================
# 6. STORE FEATURES
# ==========================================================

print("\n5. Adding store information...")

data = data.merge(
    stores,
    on="store_nbr",
    how="left",
    validate="many_to_one"
)

if data[["city", "state", "type", "cluster"]].isna().any().any():
    raise ValueError("Missing store information detected.")

print("Store information added.")


# ==========================================================
# 7. OIL PRICE DATE ALIGNMENT
# ==========================================================

print("\n6. Aligning oil prices with the daily calendar...")

oil = oil.sort_values("date").drop_duplicates(subset=["date"])

full_calendar = pd.date_range(
    start=data["date"].min(),
    end=data["date"].max(),
    freq="D"
)

oil_indexed = oil.set_index("date")

missing_calendar_dates = len(
    full_calendar.difference(oil_indexed.index)
)

oil_daily = oil_indexed.reindex(full_calendar)
oil_daily.index.name = "date"

missing_oil_before = oil_daily["dcoilwtico"].isna().sum()

oil_daily["dcoilwtico"] = (
    oil_daily["dcoilwtico"]
    .interpolate(method="time")
    .ffill()
    .bfill()
)

missing_oil_after = oil_daily["dcoilwtico"].isna().sum()

if missing_oil_after > 0:
    raise ValueError("Oil price still contains missing values.")

oil_daily = oil_daily.reset_index()

data = data.merge(
    oil_daily,
    on="date",
    how="left",
    validate="many_to_one"
)

print("Missing calendar dates added:", missing_calendar_dates)
print("Oil missing before interpolation:", missing_oil_before)
print("Oil missing after interpolation:", missing_oil_after)


# ==========================================================
# 8. HOLIDAY FEATURES
# ==========================================================

print("\n7. Creating holiday features...")

holidays["transferred"] = (
    holidays["transferred"].fillna(False).astype(bool)
)

holiday_features = (
    holidays.groupby("date")
    .agg(
        holiday_event_count=("type", "size"),
        holiday_types=("type", "nunique"),
        holiday_transferred_count=("transferred", "sum")
    )
    .reset_index()
)

holiday_features["is_holiday_event"] = 1

data = data.merge(
    holiday_features,
    on="date",
    how="left",
    validate="many_to_one"
)

data["is_holiday_event"] = (
    data["is_holiday_event"].fillna(0).astype("int8")
)

data["holiday_event_count"] = (
    data["holiday_event_count"].fillna(0).astype("int16")
)

data["holiday_types"] = (
    data["holiday_types"].fillna(0).astype("int8")
)

data["holiday_transferred_count"] = (
    data["holiday_transferred_count"].fillna(0).astype("int16")
)

print("Holiday features created.")


# ==========================================================
# 9. LAG FEATURES
# ==========================================================

print("\n8. Creating sales lag features...")

group_columns = ["store_nbr", "family"]

for lag in [1, 7, 14, 28]:

    column_name = f"sales_lag_{lag}"

    data[column_name] = (
        data.groupby(group_columns, sort=False)["sales"]
        .shift(lag)
    )

    print(column_name, "created.")


# ==========================================================
# 10. ROLLING MEAN FEATURES
# ==========================================================

print("\n9. Creating rolling mean features...")

grouped_sales = data.groupby(
    group_columns,
    sort=False
)["sales"]

for window in [7, 14, 28]:

    column_name = f"sales_rolling_mean_{window}"

    data[column_name] = grouped_sales.transform(
        lambda series: (
            series.shift(1)
            .rolling(window=window, min_periods=window)
            .mean()
        )
    )

    print(column_name, "created.")


# ==========================================================
# 11. SEPARATE TRAIN AND TEST
# ==========================================================

print("\n10. Separating engineered datasets...")

engineered_train = data[
    data["dataset_type"] == "train"
].copy()

engineered_test = data[
    data["dataset_type"] == "test"
].copy()

engineered_train = engineered_train.drop(
    columns=["dataset_type"]
)

engineered_test = engineered_test.drop(
    columns=["dataset_type", "sales"]
)

print("Engineered train shape:", engineered_train.shape)
print("Engineered test shape:", engineered_test.shape)


# ==========================================================
# 12. DEFINE MODEL FEATURES
# ==========================================================

print("\n11. Defining model features...")

feature_columns = [
    "store_nbr",
    "family",
    "onpromotion",

    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "week_of_year",
    "quarter",
    "is_weekend",
    "is_month_start",
    "is_month_end",

    "city",
    "state",
    "type",
    "cluster",

    "dcoilwtico",

    "is_holiday_event",
    "holiday_event_count",
    "holiday_types",
    "holiday_transferred_count",

    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",

    "sales_rolling_mean_7",
    "sales_rolling_mean_14",
    "sales_rolling_mean_28"
]

for column in feature_columns:
    if column not in engineered_train.columns:
        raise ValueError(f"Missing train feature: {column}")

    if column not in engineered_test.columns:
        raise ValueError(f"Missing test feature: {column}")

print("Total model features:", len(feature_columns))


# ==========================================================
# 13. FEATURE VALIDATION
# ==========================================================

print("\n12. Validating engineered features...")

train_missing = engineered_train[feature_columns].isna().sum()
test_missing = engineered_test[feature_columns].isna().sum()

feature_summary = pd.DataFrame({
    "feature": feature_columns,
    "train_missing": [
        train_missing[column] for column in feature_columns
    ],
    "test_missing": [
        test_missing[column] for column in feature_columns
    ]
})

print("\nTRAIN FEATURE MISSING VALUES")
print(train_missing.to_string())

print("\nTEST FEATURE MISSING VALUES")
print(test_missing.to_string())


# ==========================================================
# 14. CHECK IDENTIFIERS AND TARGET
# ==========================================================

print("\n13. Checking identifiers and target...")

print("Train target missing:", engineered_train["sales"].isna().sum())
print("Train duplicate IDs:", engineered_train["id"].duplicated().sum())
print("Test duplicate IDs:", engineered_test["id"].duplicated().sum())

id_overlap = len(
    set(engineered_train["id"]).intersection(
        set(engineered_test["id"])
    )
)

print("Train/Test ID overlap:", id_overlap)

if id_overlap != 0:
    raise ValueError("Train and test IDs overlap.")

if engineered_train["sales"].isna().any():
    raise ValueError("Training target contains missing values.")

if not engineered_train["id"].is_unique:
    raise ValueError("Train IDs are not unique.")

if not engineered_test["id"].is_unique:
    raise ValueError("Test IDs are not unique.")


# ==========================================================
# 15. SAVE ENGINEERED DATASETS
# ==========================================================

print("\n14. Saving engineered datasets...")

engineered_train.to_csv(
    OUTPUT_DIR / "engineered_train.csv",
    index=False
)

engineered_test.to_csv(
    OUTPUT_DIR / "engineered_test.csv",
    index=False
)

feature_summary.to_csv(
    OUTPUT_DIR / "feature_validation.csv",
    index=False
)

pd.Series(
    feature_columns,
    name="feature"
).to_csv(
    OUTPUT_DIR / "model_features.csv",
    index=False
)


# ==========================================================
# 16. GENERATE REPORT
# ==========================================================

print("\n15. Generating feature engineering report...")

report_path = OUTPUT_DIR / "Feature_Engineering_Report.txt"

with open(report_path, "w", encoding="utf-8") as report:

    report.write("=" * 70 + "\n")
    report.write("CORRECTED FEATURE ENGINEERING REPORT\n")
    report.write("=" * 70 + "\n\n")

    report.write(f"Original train shape: {train.shape}\n")
    report.write(f"Original test shape: {test.shape}\n\n")

    report.write(f"Engineered train shape: {engineered_train.shape}\n")
    report.write(f"Engineered test shape: {engineered_test.shape}\n\n")

    report.write(f"Total model features: {len(feature_columns)}\n\n")

    report.write("MODEL FEATURE LIST\n")
    for feature in feature_columns:
        report.write(feature + "\n")

    report.write("\nOIL PRICE VALIDATION\n")
    report.write(f"Missing calendar dates added: {missing_calendar_dates}\n")
    report.write(f"Missing oil values before: {missing_oil_before}\n")
    report.write(f"Missing oil values after: {missing_oil_after}\n")

    report.write("\nTRAIN FEATURE MISSING VALUES\n")
    report.write(train_missing.to_string())

    report.write("\n\nTEST FEATURE MISSING VALUES\n")
    report.write(test_missing.to_string())

    report.write("\n\nIMPORTANT NOTES\n")
    report.write(
        "1. Transactions are excluded because test transaction "
        "values are unavailable.\n"
    )
    report.write(
        "2. Oil prices are aligned to a complete daily calendar.\n"
    )
    report.write(
        "3. Internal missing oil values are time-interpolated; "
        "remaining endpoint gaps use forward/backward filling.\n"
    )
    report.write(
        "4. Lag and rolling features use previous sales only.\n"
    )
    report.write(
        "5. Missing test lag values are expected because future "
        "sales are unknown.\n"
    )
    report.write(
        "6. Test-period lag and rolling features must be updated "
        "using predictions during recursive forecasting.\n"
    )
    report.write(
        "7. Holiday features count events by date and do not "
        "represent locale-specific applicability.\n"
    )

    report.write("\nFeature engineering completed.\n")


# ==========================================================
# 17. FINAL STATUS
# ==========================================================

print("\n" + "=" * 70)
print("CORRECTED FEATURE ENGINEERING COMPLETED")
print("=" * 70)

print("\nOutput folder:", OUTPUT_DIR)

print("\nGenerated files:")
print("1. engineered_train.csv")
print("2. engineered_test.csv")
print("3. feature_validation.csv")
print("4. model_features.csv")
print("5. Feature_Engineering_Report.txt")

print("\nTransactions excluded from model features.")
print("Oil price date alignment completed.")
print("Future lag values preserved as missing for recursive forecasting.")
print("\nAll outputs saved successfully.")
