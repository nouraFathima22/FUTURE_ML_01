
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent

# --------------------------------------------------
# 1. REQUIRED FOLDERS
# --------------------------------------------------

folders = [
    "data",
    "cleaned_data",
    "eda_outputs",
    "feature_engineering",
    "model_outputs",
    "forecast_outputs",
    "analysis_outputs",
]

# --------------------------------------------------
# 2. REQUIRED FILES
# --------------------------------------------------

files = [
    "README.md",
    "01_data_inspection.py",
    "02_eda_analysis.py",
    "03_feature_engineering.py",
    "04_model_training.py",
    "05_sales_forecasting.py",
    "06_forecast_analysis.py",
    "07_final_verification.py",

    "cleaned_data/data_quality_report.txt",

    "feature_engineering/engineered_train.csv",
    "feature_engineering/engineered_test.csv",
    "feature_engineering/model_features.csv",
    "feature_engineering/feature_validation.csv",
    "feature_engineering/Feature_Engineering_Report.txt",

    "model_outputs/sales_forecasting_model.pkl",
    "model_outputs/validation_predictions.csv",
    "model_outputs/model_metrics.csv",
    "model_outputs/Model_Training_Report.txt",

    "forecast_outputs/submission.csv",
    "forecast_outputs/test_forecasts_detailed.csv",
    "forecast_outputs/Forecasting_Report.txt",

    "analysis_outputs/Business_Insights_Report.txt",
    "analysis_outputs/overall_model_metrics.csv",
    "analysis_outputs/daily_validation_analysis.csv",
    "analysis_outputs/family_model_performance.csv",
    "analysis_outputs/store_model_performance.csv",
    "analysis_outputs/forecast_by_date.csv",
    "analysis_outputs/forecast_by_family.csv",
    "analysis_outputs/forecast_by_store.csv",

    "eda_outputs/EDA_Report.txt",
]

# --------------------------------------------------
# 3. VERIFICATION
# --------------------------------------------------

print("=" * 65)
print("FUTURE INTERNS - TASK 1 FINAL VERIFICATION")
print("=" * 65)

folder_errors = []
file_errors = []

print("\n1. FOLDER CHECK")

for folder in folders:
    path = BASE / folder
    if path.is_dir():
        print(f"PASS : {folder}")
    else:
        print(f"MISSING : {folder}")
        folder_errors.append(folder)

print("\n2. FILE CHECK")

for file in files:
    path = BASE / file
    if path.is_file() and path.stat().st_size > 0:
        print(f"PASS : {file}")
    else:
        print(f"MISSING / EMPTY : {file}")
        file_errors.append(file)

# --------------------------------------------------
# 4. FORECAST VALIDATION
# --------------------------------------------------

print("\n3. FORECAST DATA CHECK")

forecast_path = BASE / "forecast_outputs/submission.csv"

forecast_errors = []

if forecast_path.is_file():
    forecast = pd.read_csv(forecast_path)

    print("Forecast rows:", len(forecast))
    print("Forecast columns:", list(forecast.columns))
    print("Missing values:", int(forecast.isnull().sum().sum()))

    if not {"id", "sales"}.issubset(forecast.columns):
        forecast_errors.append("Required columns missing")
        print("ERROR: Required columns id and sales are missing.")
    else:
        duplicate_ids = int(forecast["id"].duplicated().sum())
        negative_sales = int((forecast["sales"] < 0).sum())
        missing_values = int(forecast[["id", "sales"]].isnull().sum().sum())

        print("Duplicate IDs:", duplicate_ids)
        print("Negative predictions:", negative_sales)

        if len(forecast) != 28512:
            forecast_errors.append("Unexpected forecast row count")

        if duplicate_ids > 0:
            forecast_errors.append("Duplicate forecast IDs")

        if negative_sales > 0:
            forecast_errors.append("Negative sales predictions")

        if missing_values > 0:
            forecast_errors.append("Missing forecast values")
else:
    forecast_errors.append("Forecast submission file missing")

# --------------------------------------------------
# 5. README VALIDATION
# --------------------------------------------------

print("\n4. README CHECK")

readme_path = BASE / "README.md"

if readme_path.is_file():
    content = readme_path.read_text(encoding="utf-8")
    print("README size:", len(content), "characters")
    print("README is non-empty:", bool(content.strip()))

    if not content.strip():
        file_errors.append("README.md is empty")
else:
    print("README.md not found")
    file_errors.append("README.md")

# --------------------------------------------------
# 6. FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL VERIFICATION SUMMARY")
print("=" * 65)

print("Missing folders:", len(folder_errors))
print("Missing or empty files:", len(file_errors))
print("Forecast errors:", len(forecast_errors))

if not folder_errors and not file_errors and not forecast_errors:
    print("\nALL VERIFICATION CHECKS PASSED!")
    print("TASK 1 FILE VERIFICATION SUCCESSFUL.")
else:
    print("\nVERIFICATION NEEDS ATTENTION.")

    if folder_errors:
        print("\nFolder issues:", folder_errors)

    if file_errors:
        print("\nFile issues:", file_errors)

    if forecast_errors:
        print("\nForecast issues:", forecast_errors)

print("=" * 65)
