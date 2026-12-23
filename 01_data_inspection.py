import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "cleaned_data"

OUTPUT_DIR.mkdir(exist_ok=True)

FILES = [
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
    "sample_submission.csv"
]

KEY_COLUMNS = {
    "train.csv": ["id"],
    "test.csv": ["id"],
    "stores.csv": ["store_nbr"],
    "oil.csv": ["date"],
    "holidays_events.csv": [],
    "transactions.csv": ["date", "store_nbr"],
    "sample_submission.csv": ["id"]
}

report = []

def log(message=""):
    print(message)
    report.append(str(message))


# --------------------------------------------------
# 2. LOAD AND INSPECT DATASETS
# --------------------------------------------------

datasets = {}

for file in FILES:

    file_path = DATA_DIR / file

    log("\n" + "=" * 70)
    log(f"DATASET: {file}")
    log("=" * 70)

    if not file_path.exists():
        log(f"ERROR: {file} not found!")
        continue

    df = pd.read_csv(file_path, low_memory=False)

    log(f"Dimensions: {df.shape}")
    log(f"Columns: {df.columns.tolist()}")

    log("\nData Types:")
    log(df.dtypes.to_string())

    log("\nMissing Values:")
    log(df.isnull().sum().to_string())

    log(f"Total Missing: {df.isnull().sum().sum()}")

    blank_count = 0

    for col in df.select_dtypes(include="object").columns:
        blank_count += df[col].astype(str).str.strip().eq("").sum()

    log(f"Blank / Whitespace Cells: {blank_count}")

    log(f"Complete Duplicate Rows: {df.duplicated().sum()}")

    keys = KEY_COLUMNS[file]

    if keys:
        log(
            f"Duplicate Key Records ({keys}): "
            f"{df.duplicated(subset=keys).sum()}"
        )

    # Date validation
    if "date" in df.columns:

        parsed_dates = pd.to_datetime(
            df["date"], errors="coerce"
        )

        log(
            f"Invalid Dates: "
            f"{parsed_dates.isna().sum()}"
        )

        if parsed_dates.notna().any():
            log(f"First Date: {parsed_dates.min()}")
            log(f"Last Date: {parsed_dates.max()}")
            log(f"Unique Dates: {parsed_dates.nunique()}")

    # Numeric validation
    numeric_df = df.select_dtypes(include=np.number)

    if not numeric_df.empty:

        log("\nInfinite Values:")
        log(
            np.isinf(numeric_df).sum().to_string()
        )

        log("\nNegative Values:")
        log(
            numeric_df.lt(0).sum().to_string()
        )

        log("\nZero Values:")
        log(
            numeric_df.eq(0).sum().to_string()
        )

    datasets[file] = df


# --------------------------------------------------
# 3. DATA CLEANING
# --------------------------------------------------

cleaned = {}

log("\n\n" + "=" * 70)
log("DATA CLEANING STARTED")
log("=" * 70)

for file, original_df in datasets.items():

    df = original_df.copy()

    log(f"\nCleaning: {file}")

    # Remove exact duplicate rows only
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)

    log(f"Exact duplicate rows removed: {removed}")

    # Remove leading and trailing spaces
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

        # Convert empty strings into missing values
        df[col] = df[col].replace("", np.nan)

    # Convert date column into datetime
    if "date" in df.columns:

        df["date"] = pd.to_datetime(
            df["date"], errors="coerce"
        )

    # Replace infinite numeric values with NaN
    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    df[numeric_cols] = df[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    # Oil price missing-value handling
    if file == "oil.csv":

        missing_before = df["dcoilwtico"].isna().sum()

        df = df.sort_values("date")

        df = df.set_index("date")

        df["dcoilwtico"] = df[
            "dcoilwtico"
        ].interpolate(
            method="time",
            limit_direction="both"
        )

        df = df.reset_index()

        missing_after = df["dcoilwtico"].isna().sum()

        log(
            f"Oil missing values before cleaning: "
            f"{missing_before}"
        )

        log(
            f"Oil missing values after cleaning: "
            f"{missing_after}"
        )

    # Do not replace zero sales
    if file == "train.csv":
        log(
            "Zero sales records preserved as valid observations."
        )

    # Do not replace sample submission placeholder values
    if file == "sample_submission.csv":
        log(
            "Sample submission zero values preserved as placeholders."
        )

    # Save cleaned dataset
    output_file = OUTPUT_DIR / file

    df.to_csv(output_file, index=False)

    cleaned[file] = df

    log(f"Saved: {output_file}")


# --------------------------------------------------
# 4. CROSS-DATASET CONSISTENCY CHECKS
# --------------------------------------------------

log("\n\n" + "=" * 70)
log("CROSS-DATASET CONSISTENCY CHECKS")
log("=" * 70)

if all(
    f in cleaned for f in
    ["train.csv", "test.csv", "stores.csv"]
):

    train = cleaned["train.csv"]
    test = cleaned["test.csv"]
    stores = cleaned["stores.csv"]

    valid_stores = set(stores["store_nbr"])

    for name, df in [
        ("Train", train),
        ("Test", test)
    ]:

        unknown = set(df["store_nbr"]) - valid_stores

        log(f"{name} unknown store IDs: {len(unknown)}")

    train_families = set(train["family"])
    test_families = set(test["family"])

    log(
        "Families only in train: "
        f"{train_families - test_families}"
    )

    log(
        "Families only in test: "
        f"{test_families - train_families}"
    )


if all(
    f in cleaned for f in
    ["test.csv", "sample_submission.csv"]
):

    test_ids = cleaned["test.csv"]["id"]
    submission_ids = cleaned[
        "sample_submission.csv"
    ]["id"]

    log(
        "Test and submission IDs match in same order: "
        f"{test_ids.reset_index(drop=True).equals(submission_ids.reset_index(drop=True))}"
    )


# --------------------------------------------------
# 5. FINAL VALIDATION
# --------------------------------------------------

log("\n\n" + "=" * 70)
log("FINAL DATA VALIDATION")
log("=" * 70)

for file, df in cleaned.items():

    log(f"\n{file}")

    log(f"Rows: {len(df)}")
    log(f"Columns: {len(df.columns)}")

    log(
        f"Missing Values: {df.isnull().sum().sum()}"
    )

    log(
        f"Duplicate Rows: {df.duplicated().sum()}"
    )

    if "date" in df.columns:
        log(
            f"Invalid Dates: "
            f"{pd.to_datetime(df['date'], errors='coerce').isna().sum()}"
        )


# --------------------------------------------------
# 6. SAVE FINAL REPORT
# --------------------------------------------------

report_path = OUTPUT_DIR / "data_quality_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report))

log("\n" + "=" * 70)
log("DATA INSPECTION AND CLEANING COMPLETED!")
log("=" * 70)

print("\nCleaned datasets folder:", OUTPUT_DIR)
print("Final report:", report_path)