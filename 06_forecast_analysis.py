
# ================================================================
# FUTURE INTERNS - MACHINE LEARNING TASK 1
# STEP 06: FORECAST ANALYSIS AND BUSINESS INSIGHTS
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------
# 1. PATH CONFIGURATION
# ------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "model_outputs")
FORECAST_DIR = os.path.join(BASE_DIR, "forecast_outputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "analysis_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

VALIDATION_FILE = os.path.join(
    MODEL_DIR, "validation_predictions.csv"
)

METRICS_FILE = os.path.join(
    MODEL_DIR, "model_metrics.csv"
)

FORECAST_FILE = os.path.join(
    FORECAST_DIR, "test_forecasts_detailed.csv"
)

# ------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def validate_columns(data, required_columns, dataset_name):
    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


def calculate_metrics(data):
    actual = data["actual_sales"].to_numpy(dtype=float)
    predicted = data["predicted_sales"].to_numpy(dtype=float)

    error = predicted - actual

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(error)) / total_actual * 100
        if total_actual != 0 else np.nan
    )

    bias = np.mean(error)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percentage": wape,
        "Mean_Error_Bias": bias
    }


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# ------------------------------------------------
# 3. LOAD DATA
# ------------------------------------------------

print_section("FORECAST ANALYSIS - BUSINESS INSIGHTS")

print("1. Loading analysis datasets...")

required_files = [
    VALIDATION_FILE,
    METRICS_FILE,
    FORECAST_FILE
]

for file_path in required_files:
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

validation = pd.read_csv(
    VALIDATION_FILE,
    parse_dates=["date"]
)

forecast = pd.read_csv(
    FORECAST_FILE,
    parse_dates=["date"]
)

existing_metrics = pd.read_csv(METRICS_FILE)

print("All datasets loaded successfully.")

# ------------------------------------------------
# 4. DATA VALIDATION
# ------------------------------------------------

print_section("2. DATA VALIDATION")

validate_columns(
    validation,
    [
        "date",
        "store_nbr",
        "family",
        "actual_sales",
        "predicted_sales"
    ],
    "Validation dataset"
)

validate_columns(
    forecast,
    [
        "id",
        "date",
        "store_nbr",
        "family",
        "predicted_sales"
    ],
    "Forecast dataset"
)

if validation.empty or forecast.empty:
    raise ValueError("An analysis dataset is empty.")

numeric_validation_columns = [
    "actual_sales",
    "predicted_sales"
]

for column in numeric_validation_columns:
    validation[column] = pd.to_numeric(
        validation[column],
        errors="coerce"
    )

forecast["predicted_sales"] = pd.to_numeric(
    forecast["predicted_sales"],
    errors="coerce"
)

if validation[numeric_validation_columns].isna().any().any():
    raise ValueError(
        "Missing or invalid values in validation predictions."
    )

if forecast["predicted_sales"].isna().any():
    raise ValueError(
        "Missing or invalid values in final forecasts."
    )

if not np.isfinite(
    validation[numeric_validation_columns].to_numpy()
).all():
    raise ValueError(
        "Non-finite validation values detected."
    )

if not np.isfinite(
    forecast["predicted_sales"].to_numpy()
).all():
    raise ValueError(
        "Non-finite forecast values detected."
    )

if (validation["actual_sales"] < 0).any():
    raise ValueError("Negative actual sales detected.")

if (validation["predicted_sales"] < 0).any():
    raise ValueError("Negative validation predictions detected.")

if (forecast["predicted_sales"] < 0).any():
    raise ValueError("Negative forecast predictions detected.")

if validation.duplicated(
    subset=["date", "store_nbr", "family"]
).any():
    raise ValueError("Duplicate validation records detected.")

if forecast["id"].duplicated().any():
    raise ValueError("Duplicate forecast IDs detected.")

print("Validation rows:", len(validation))
print("Forecast rows:", len(forecast))
print("Validation and forecast data checks passed.")

# ------------------------------------------------
# 5. OVERALL MODEL PERFORMANCE
# ------------------------------------------------

print_section("3. OVERALL MODEL PERFORMANCE")

overall_metrics = calculate_metrics(validation)

metrics_df = pd.DataFrame(
    list(overall_metrics.items()),
    columns=["Metric", "Value"]
)

metrics_df.to_csv(
    os.path.join(OUTPUT_DIR, "overall_model_metrics.csv"),
    index=False
)

print(metrics_df.to_string(index=False))

# ------------------------------------------------
# 6. DAILY VALIDATION ANALYSIS
# ------------------------------------------------

print_section("4. DAILY VALIDATION ANALYSIS")

daily_validation = (
    validation.groupby("date")
    .agg(
        actual_sales=("actual_sales", "sum"),
        predicted_sales=("predicted_sales", "sum")
    )
    .reset_index()
)

daily_validation["absolute_error"] = abs(
    daily_validation["actual_sales"]
    - daily_validation["predicted_sales"]
)

daily_validation["percentage_error"] = np.where(
    daily_validation["actual_sales"] != 0,
    daily_validation["absolute_error"]
    / daily_validation["actual_sales"] * 100,
    np.nan
)

daily_validation.to_csv(
    os.path.join(OUTPUT_DIR, "daily_validation_analysis.csv"),
    index=False
)

print(daily_validation.to_string(index=False))

# ------------------------------------------------
# 7. FAMILY-WISE MODEL PERFORMANCE
# ------------------------------------------------

print_section("5. FAMILY-WISE MODEL PERFORMANCE")

family_metrics = []

for family, group in validation.groupby("family"):

    result = calculate_metrics(group)

    family_metrics.append({
        "family": family,
        "records": len(group),
        **result
    })

family_performance = pd.DataFrame(family_metrics)

family_performance = family_performance.sort_values(
    "WAPE_Percentage",
    ascending=False,
    na_position="last"
)

family_performance.to_csv(
    os.path.join(OUTPUT_DIR, "family_model_performance.csv"),
    index=False
)

print("Families with highest WAPE:")
print(
    family_performance.head(10).to_string(index=False)
)

print("\nFamilies with lowest WAPE:")
print(
    family_performance.tail(10).to_string(index=False)
)

# ------------------------------------------------
# 8. STORE-WISE MODEL PERFORMANCE
# ------------------------------------------------

print_section("6. STORE-WISE MODEL PERFORMANCE")

store_metrics = []

for store, group in validation.groupby("store_nbr"):

    result = calculate_metrics(group)

    store_metrics.append({
        "store_nbr": store,
        "records": len(group),
        **result
    })

store_performance = pd.DataFrame(store_metrics)

store_performance = store_performance.sort_values(
    "WAPE_Percentage",
    ascending=False,
    na_position="last"
)

store_performance.to_csv(
    os.path.join(OUTPUT_DIR, "store_model_performance.csv"),
    index=False
)

print("Store-wise performance saved.")
print(
    store_performance.head(10).to_string(index=False)
)

# ------------------------------------------------
# 9. FINAL FORECAST ANALYSIS
# ------------------------------------------------

print_section("7. FINAL FORECAST ANALYSIS")

forecast_by_date = (
    forecast.groupby("date")
    .agg(
        total_predicted_sales=("predicted_sales", "sum"),
        average_predicted_sales=("predicted_sales", "mean")
    )
    .reset_index()
)

forecast_by_family = (
    forecast.groupby("family")
    .agg(
        total_predicted_sales=("predicted_sales", "sum"),
        average_predicted_sales=("predicted_sales", "mean")
    )
    .reset_index()
    .sort_values(
        "total_predicted_sales",
        ascending=False
    )
)

forecast_by_store = (
    forecast.groupby("store_nbr")
    .agg(
        total_predicted_sales=("predicted_sales", "sum"),
        average_predicted_sales=("predicted_sales", "mean")
    )
    .reset_index()
    .sort_values(
        "total_predicted_sales",
        ascending=False
    )
)

forecast_by_date.to_csv(
    os.path.join(OUTPUT_DIR, "forecast_by_date.csv"),
    index=False
)

forecast_by_family.to_csv(
    os.path.join(OUTPUT_DIR, "forecast_by_family.csv"),
    index=False
)

forecast_by_store.to_csv(
    os.path.join(OUTPUT_DIR, "forecast_by_store.csv"),
    index=False
)

print("Total forecasted sales:",
      round(forecast["predicted_sales"].sum(), 2))

print("\nTop 10 predicted product families:")
print(
    forecast_by_family.head(10).to_string(index=False)
)

print("\nTop 10 predicted stores:")
print(
    forecast_by_store.head(10).to_string(index=False)
)

# ------------------------------------------------
# 10. CHART 1 - ACTUAL VS PREDICTED DAILY SALES
# ------------------------------------------------

print_section("8. GENERATING VISUALIZATIONS")

plt.figure(figsize=(14, 6))

plt.plot(
    daily_validation["date"],
    daily_validation["actual_sales"],
    label="Actual Sales",
    marker="o"
)

plt.plot(
    daily_validation["date"],
    daily_validation["predicted_sales"],
    label="Predicted Sales",
    marker="o"
)

plt.title("Daily Actual vs Predicted Sales - Validation")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)

save_chart("01_actual_vs_predicted_sales.png")

# ------------------------------------------------
# 11. CHART 2 - PREDICTION ERROR DISTRIBUTION
# ------------------------------------------------

validation["prediction_error"] = (
    validation["predicted_sales"]
    - validation["actual_sales"]
)

plt.figure(figsize=(10, 6))

plt.hist(
    validation["prediction_error"],
    bins=60,
    edgecolor="black"
)

plt.title("Distribution of Prediction Errors")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)

save_chart("02_prediction_error_distribution.png")

# ------------------------------------------------
# 12. CHART 3 - ACTUAL VS PREDICTED SCATTER
# ------------------------------------------------

plt.figure(figsize=(8, 8))

plt.scatter(
    validation["actual_sales"],
    validation["predicted_sales"],
    alpha=0.25
)

max_value = max(
    validation["actual_sales"].max(),
    validation["predicted_sales"].max()
)

plt.plot(
    [0, max_value],
    [0, max_value],
    linestyle="--"
)

plt.title("Actual vs Predicted Sales")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.grid(alpha=0.3)

save_chart("03_actual_vs_predicted_scatter.png")

# ------------------------------------------------
# 13. CHART 4 - TOP FORECASTED PRODUCT FAMILIES
# ------------------------------------------------

top_families = forecast_by_family.head(10).sort_values(
    "total_predicted_sales"
)

plt.figure(figsize=(12, 7))

plt.barh(
    top_families["family"],
    top_families["total_predicted_sales"]
)

plt.title("Top 10 Forecasted Product Families")
plt.xlabel("Total Predicted Sales")
plt.ylabel("Product Family")
plt.grid(axis="x", alpha=0.3)

save_chart("04_top_forecasted_families.png")

# ------------------------------------------------
# 14. CHART 5 - DAILY FINAL FORECAST
# ------------------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    forecast_by_date["date"],
    forecast_by_date["total_predicted_sales"],
    marker="o"
)

plt.title("Daily Total Sales Forecast - August 2017")
plt.xlabel("Date")
plt.ylabel("Total Predicted Sales")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

save_chart("05_daily_sales_forecast.png")

print("All 5 visualizations generated successfully.")

# ------------------------------------------------
# 15. GENERATE BUSINESS INSIGHTS
# ------------------------------------------------

print_section("9. GENERATING BUSINESS INSIGHTS")

top_family = forecast_by_family.iloc[0]
top_store = forecast_by_store.iloc[0]
highest_daily = forecast_by_date.loc[
    forecast_by_date["total_predicted_sales"].idxmax()
]

lowest_daily = forecast_by_date.loc[
    forecast_by_date["total_predicted_sales"].idxmin()
]

best_family = family_performance.loc[
    family_performance["WAPE_Percentage"].idxmin()
]

worst_family = family_performance.loc[
    family_performance["WAPE_Percentage"].idxmax()
]

total_forecast = forecast["predicted_sales"].sum()

insights = [
    "SALES FORECASTING - BUSINESS INSIGHTS",
    "=" * 65,
    "",
    "1. MODEL PERFORMANCE",
    f"MAE: {overall_metrics['MAE']:.4f}",
    f"RMSE: {overall_metrics['RMSE']:.4f}",
    f"WAPE: {overall_metrics['WAPE_Percentage']:.2f}%",
    f"Mean Error Bias: {overall_metrics['Mean_Error_Bias']:.4f}",
    "",
    "2. FORECAST OVERVIEW",
    f"Forecast Period: {forecast['date'].min().date()} to {forecast['date'].max().date()}",
    f"Forecast Records: {len(forecast)}",
    f"Total Predicted Sales: {total_forecast:.2f}",
    f"Average Predicted Sales per Record: {forecast['predicted_sales'].mean():.2f}",
    "",
    "3. PRODUCT FAMILY INSIGHTS",
    f"Highest Forecasted Family: {top_family['family']}",
    f"Predicted Sales: {top_family['total_predicted_sales']:.2f}",
    f"Lowest WAPE Family: {best_family['family']}",
    f"Lowest Family WAPE: {best_family['WAPE_Percentage']:.2f}%",
    f"Highest WAPE Family: {worst_family['family']}",
    f"Highest Family WAPE: {worst_family['WAPE_Percentage']:.2f}%",
    "",
    "4. STORE INSIGHTS",
    f"Highest Forecasted Store: {top_store['store_nbr']}",
    f"Predicted Sales: {top_store['total_predicted_sales']:.2f}",
    "",
    "5. DAILY FORECAST INSIGHTS",
    f"Highest Forecast Date: {highest_daily['date'].date()}",
    f"Highest Daily Forecast: {highest_daily['total_predicted_sales']:.2f}",
    f"Lowest Forecast Date: {lowest_daily['date'].date()}",
    f"Lowest Daily Forecast: {lowest_daily['total_predicted_sales']:.2f}",
    "",
    "6. BUSINESS RECOMMENDATIONS",
    "- Use product-family forecasts to support inventory planning.",
    "- Review high-demand product families for stock availability.",
    "- Use store-level forecasts to support demand planning.",
    "- Monitor categories with higher validation errors.",
    "- Update the model when new actual sales data becomes available.",
    "",
    "7. IMPORTANT LIMITATION",
    "The final test dataset does not contain actual sales values.",
    "Therefore, final test forecasts cannot be directly evaluated.",
    "Business insights from the test period are based on predictions.",
    "",
    "8. OUTPUT FILES",
    "overall_model_metrics.csv",
    "daily_validation_analysis.csv",
    "family_model_performance.csv",
    "store_model_performance.csv",
    "forecast_by_date.csv",
    "forecast_by_family.csv",
    "forecast_by_store.csv",
    "Five PNG visualization files",
    "Business_Insights_Report.txt"
]

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "Business_Insights_Report.txt"
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(insights))

# ------------------------------------------------
# 16. FINAL SUMMARY
# ------------------------------------------------

print_section("STEP 06 COMPLETED SUCCESSFULLY")

print("Overall WAPE:",
      round(overall_metrics["WAPE_Percentage"], 2), "%")

print("Total predicted sales:",
      round(total_forecast, 2))

print("Top forecasted family:",
      top_family["family"])

print("Top forecasted store:",
      top_store["store_nbr"])

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nGenerated charts:")
print("1. Actual vs Predicted Sales")
print("2. Prediction Error Distribution")
print("3. Actual vs Predicted Scatter")
print("4. Top Forecasted Product Families")
print("5. Daily Sales Forecast")

print("\nBusiness insights report generated.")
