
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================================
# 1. PROJECT PATHS AND FOLDER SETUP
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "cleaned_data"
OUTPUT_DIR = BASE_DIR / "eda_outputs"
CHART_DIR = OUTPUT_DIR / "charts"

OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("SALES AND DEMAND FORECASTING - EDA")
print("=" * 70)


# ==========================================================
# 2. LOAD CLEANED DATASETS
# ==========================================================

print("\nLoading cleaned datasets...")

train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"])
stores = pd.read_csv(DATA_DIR / "stores.csv")
oil = pd.read_csv(DATA_DIR / "oil.csv", parse_dates=["date"])
holidays = pd.read_csv(
    DATA_DIR / "holidays_events.csv",
    parse_dates=["date"]
)
transactions = pd.read_csv(
    DATA_DIR / "transactions.csv",
    parse_dates=["date"]
)

print("All required datasets loaded successfully.")


# ==========================================================
# 3. BASIC SALES STATISTICS
# ==========================================================

print("\n1. BASIC SALES STATISTICS")

sales_summary = train["sales"].describe()

print(sales_summary)

total_sales = train["sales"].sum()
average_sales = train["sales"].mean()
median_sales = train["sales"].median()
maximum_sales = train["sales"].max()
minimum_sales = train["sales"].min()
zero_sales = (train["sales"] == 0).sum()

print("\nTotal Sales:", total_sales)
print("Average Sales:", average_sales)
print("Median Sales:", median_sales)
print("Maximum Sales:", maximum_sales)
print("Minimum Sales:", minimum_sales)
print("Zero Sales Records:", zero_sales)

sales_summary.to_csv(OUTPUT_DIR / "sales_statistics.csv")


# ==========================================================
# 4. DAILY SALES TREND
# ==========================================================

print("\n2. DAILY SALES TREND")

daily_sales = (
    train.groupby("date")["sales"]
    .sum()
    .reset_index()
)

daily_sales.to_csv(
    OUTPUT_DIR / "daily_sales.csv",
    index=False
)

plt.figure(figsize=(15, 6))
plt.plot(daily_sales["date"], daily_sales["sales"])
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHART_DIR / "daily_sales_trend.png")
plt.close()

print("Daily sales trend completed.")


# ==========================================================
# 5. MONTHLY SALES TREND
# ==========================================================

print("\n3. MONTHLY SALES TREND")

train["year_month"] = train["date"].dt.to_period("M").astype(str)

monthly_sales = (
    train.groupby("year_month")["sales"]
    .sum()
    .reset_index()
)

monthly_sales.to_csv(
    OUTPUT_DIR / "monthly_sales.csv",
    index=False
)

plt.figure(figsize=(15, 6))
plt.plot(
    monthly_sales["year_month"],
    monthly_sales["sales"],
    marker="o"
)
plt.title("Monthly Sales Trend")
plt.xlabel("Year-Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(CHART_DIR / "monthly_sales_trend.png")
plt.close()

print("Monthly sales trend completed.")


# ==========================================================
# 6. STORE-WISE SALES ANALYSIS
# ==========================================================

print("\n4. STORE-WISE SALES ANALYSIS")

store_sales = (
    train.groupby("store_nbr")["sales"]
    .sum()
    .reset_index()
    .sort_values("sales", ascending=False)
)

store_sales = store_sales.merge(
    stores,
    on="store_nbr",
    how="left"
)

store_sales.to_csv(
    OUTPUT_DIR / "store_wise_sales.csv",
    index=False
)

top_stores = store_sales.head(10)

plt.figure(figsize=(12, 6))
plt.bar(
    top_stores["store_nbr"].astype(str),
    top_stores["sales"]
)
plt.title("Top 10 Stores by Total Sales")
plt.xlabel("Store Number")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig(CHART_DIR / "top_10_stores.png")
plt.close()

print("Top 10 Stores:")
print(top_stores[["store_nbr", "city", "sales"]])


# ==========================================================
# 7. PRODUCT FAMILY SALES ANALYSIS
# ==========================================================

print("\n5. PRODUCT FAMILY SALES ANALYSIS")

family_sales = (
    train.groupby("family")["sales"]
    .sum()
    .reset_index()
    .sort_values("sales", ascending=False)
)

family_sales.to_csv(
    OUTPUT_DIR / "family_wise_sales.csv",
    index=False
)

top_families = family_sales.head(10)

plt.figure(figsize=(12, 7))
plt.barh(
    top_families["family"],
    top_families["sales"]
)
plt.title("Top 10 Product Families by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product Family")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(CHART_DIR / "top_10_families.png")
plt.close()

print("Top 10 Product Families:")
print(top_families)


# ==========================================================
# 8. DAY-WISE SALES ANALYSIS
# ==========================================================

print("\n6. DAY-WISE SALES ANALYSIS")

train["day_name"] = train["date"].dt.day_name()
train["day_number"] = train["date"].dt.dayofweek

weekday_sales = (
    train.groupby(["day_number", "day_name"])["sales"]
    .mean()
    .reset_index()
    .sort_values("day_number")
)

weekday_sales.to_csv(
    OUTPUT_DIR / "weekday_sales.csv",
    index=False
)

plt.figure(figsize=(10, 5))
plt.bar(
    weekday_sales["day_name"],
    weekday_sales["sales"]
)
plt.title("Average Sales by Day of Week")
plt.xlabel("Day")
plt.ylabel("Average Sales")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(CHART_DIR / "weekday_sales.png")
plt.close()

print(weekday_sales)


# ==========================================================
# 9. PROMOTION ANALYSIS
# ==========================================================

print("\n7. PROMOTION ANALYSIS")

promotion_sales = (
    train.groupby("onpromotion")["sales"]
    .agg(["mean", "median", "count"])
    .reset_index()
)

promotion_sales.to_csv(
    OUTPUT_DIR / "promotion_analysis.csv",
    index=False
)

plt.figure(figsize=(10, 5))
plt.scatter(
    promotion_sales["onpromotion"],
    promotion_sales["mean"]
)
plt.title("Average Sales by Promotion Count")
plt.xlabel("Number of Items on Promotion")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.savefig(CHART_DIR / "promotion_analysis.png")
plt.close()

print(promotion_sales)


# ==========================================================
# 10. STORE TRANSACTION ANALYSIS
# ==========================================================

print("\n8. TRANSACTION ANALYSIS")

store_daily_sales = (
    train.groupby(["date", "store_nbr"])["sales"]
    .sum()
    .reset_index()
)

transaction_analysis = store_daily_sales.merge(
    transactions,
    on=["date", "store_nbr"],
    how="inner"
)

transaction_analysis.to_csv(
    OUTPUT_DIR / "sales_transactions_analysis.csv",
    index=False
)

correlation = transaction_analysis[
    ["sales", "transactions"]
].corr().iloc[0, 1]

print("Sales and Transactions Correlation:", correlation)

plt.figure(figsize=(8, 6))
plt.scatter(
    transaction_analysis["transactions"],
    transaction_analysis["sales"],
    alpha=0.2
)
plt.title("Sales vs Transactions")
plt.xlabel("Number of Transactions")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig(CHART_DIR / "sales_vs_transactions.png")
plt.close()


# ==========================================================
# 11. OIL PRICE ANALYSIS
# ==========================================================

print("\n9. OIL PRICE ANALYSIS")

daily_total_sales = (
    train.groupby("date")["sales"]
    .sum()
    .reset_index()
)

oil_sales = daily_total_sales.merge(
    oil,
    on="date",
    how="inner"
)

oil_sales.to_csv(
    OUTPUT_DIR / "oil_sales_analysis.csv",
    index=False
)

oil_correlation = oil_sales[
    ["sales", "dcoilwtico"]
].corr().iloc[0, 1]

print("Sales and Oil Price Correlation:", oil_correlation)

fig, ax1 = plt.subplots(figsize=(14, 6))

ax1.plot(
    oil_sales["date"],
    oil_sales["sales"],
    label="Daily Sales"
)
ax1.set_xlabel("Date")
ax1.set_ylabel("Daily Sales")

ax2 = ax1.twinx()
ax2.plot(
    oil_sales["date"],
    oil_sales["dcoilwtico"],
    label="Oil Price"
)
ax2.set_ylabel("Oil Price")

plt.title("Daily Sales and Oil Price Trend")
fig.tight_layout()
plt.savefig(CHART_DIR / "sales_oil_trend.png")
plt.close()


# ==========================================================
# 12. HOLIDAY ANALYSIS
# ==========================================================

print("\n10. HOLIDAY ANALYSIS")

# This is a date-level comparison.
# It does not distinguish holiday locale or store location.

holiday_dates = holidays[["date"]].drop_duplicates().copy()
holiday_dates["is_holiday"] = 1

daily_holiday_sales = daily_total_sales.merge(
    holiday_dates,
    on="date",
    how="left"
)

daily_holiday_sales["is_holiday"] = (
    daily_holiday_sales["is_holiday"]
    .fillna(0)
    .astype(int)
)

holiday_analysis = (
    daily_holiday_sales.groupby("is_holiday")["sales"]
    .agg(["mean", "median", "sum", "count"])
    .reset_index()
)

holiday_analysis["day_type"] = holiday_analysis[
    "is_holiday"
].map({
    0: "Non-Holiday",
    1: "Holiday"
})

holiday_analysis.to_csv(
    OUTPUT_DIR / "holiday_analysis.csv",
    index=False
)

plt.figure(figsize=(8, 5))
plt.bar(
    holiday_analysis["day_type"],
    holiday_analysis["mean"]
)
plt.title("Average Daily Sales: Holiday vs Non-Holiday")
plt.xlabel("Day Type")
plt.ylabel("Average Daily Sales")
plt.tight_layout()
plt.savefig(CHART_DIR / "holiday_analysis.png")
plt.close()

print(holiday_analysis)


# ==========================================================
# 13. SALES BY STORE TYPE
# ==========================================================

print("\n11. STORE TYPE ANALYSIS")

store_type_sales = (
    train.groupby("store_nbr")["sales"]
    .sum()
    .reset_index()
    .merge(stores, on="store_nbr", how="left")
)

type_sales = (
    store_type_sales.groupby("type")["sales"]
    .sum()
    .reset_index()
    .sort_values("sales", ascending=False)
)

type_sales.to_csv(
    OUTPUT_DIR / "store_type_sales.csv",
    index=False
)

plt.figure(figsize=(8, 5))
plt.bar(
    type_sales["type"],
    type_sales["sales"]
)
plt.title("Total Sales by Store Type")
plt.xlabel("Store Type")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig(CHART_DIR / "store_type_sales.png")
plt.close()

print(type_sales)


# ==========================================================
# 14. SAVE EDA REPORT
# ==========================================================

print("\n12. GENERATING EDA REPORT")

report_path = OUTPUT_DIR / "EDA_Report.txt"

with open(report_path, "w", encoding="utf-8") as report:

    report.write("=" * 65 + "\n")
    report.write("SALES AND DEMAND FORECASTING - EDA REPORT\n")
    report.write("=" * 65 + "\n\n")

    report.write("1. BASIC SALES STATISTICS\n")
    report.write(str(sales_summary))
    report.write("\n\n")

    report.write(f"Total Sales: {total_sales}\n")
    report.write(f"Average Sales: {average_sales}\n")
    report.write(f"Median Sales: {median_sales}\n")
    report.write(f"Maximum Sales: {maximum_sales}\n")
    report.write(f"Minimum Sales: {minimum_sales}\n")
    report.write(f"Zero Sales Records: {zero_sales}\n\n")

    report.write("2. TOP 10 STORES\n")
    report.write(top_stores.to_string(index=False))
    report.write("\n\n")

    report.write("3. TOP 10 PRODUCT FAMILIES\n")
    report.write(top_families.to_string(index=False))
    report.write("\n\n")

    report.write("4. WEEKDAY SALES\n")
    report.write(weekday_sales.to_string(index=False))
    report.write("\n\n")

    report.write("5. PROMOTION ANALYSIS\n")
    report.write(promotion_sales.to_string(index=False))
    report.write("\n\n")

    report.write(
        f"6. SALES-TRANSACTIONS CORRELATION: {correlation}\n\n"
    )

    report.write(
        f"7. SALES-OIL PRICE CORRELATION: {oil_correlation}\n\n"
    )

    report.write("8. HOLIDAY ANALYSIS\n")
    report.write(holiday_analysis.to_string(index=False))
    report.write("\n\n")

    report.write("9. STORE TYPE ANALYSIS\n")
    report.write(type_sales.to_string(index=False))
    report.write("\n\n")

    report.write("EDA completed successfully.\n")
    report.write(
        "Note: Correlation shows association, not causation.\n"
    )
    report.write(
        "Holiday comparison uses any event date and does not "
        "account for locale-specific applicability.\n"
    )

print("EDA report saved.")


# ==========================================================
# 15. FINAL OUTPUT
# ==========================================================

print("\n" + "=" * 70)
print("EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nOutput Folder:", OUTPUT_DIR)
print("Charts Folder:", CHART_DIR)
print("Report File:", report_path)

print("\nGenerated charts and analysis files are ready.")
