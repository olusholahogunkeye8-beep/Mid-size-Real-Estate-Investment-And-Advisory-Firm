import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os






plt.style.use("seaborn-v0_8")



print("Working directory:", os.getcwd())

df = pd.read_csv(
    "../data/processed/cleaned_real_estate_sales.csv",
    parse_dates=["Date Recorded"]
)


print(df.head())

print("Shape:", df.shape)
print("Columns:")
print(df.columns)

sales_trend = (
    df
    .groupby('year', as_index=False)['Sale Amount']
    .mean()
    .sort_values('year')
)

print(sales_trend.head())

print(sales_trend.tail())


plt.figure(figsize=(10, 5))
plt.plot(
    sales_trend['year'],
    sales_trend['Sale Amount']
)
plt.title("Average Real Estate Sale Price Over Time")
plt.xlabel("Year")
plt.ylabel("Average Sale Amount")
plt.grid(True)
plt.tight_layout()
plt.show()

'''Insight:
Average sale prices show clear variation over time,
indicating changing market conditions across years.

Business implication:
Understanding long-term price trends helps investors
time market entry and supports pricing strategies for sales teams.
'''


top_towns = (
    df
    .groupby('Town', as_index=False)['Sale Amount']
    .mean()
    .sort_values('Sale Amount', ascending=False)
    .head(10)
)
print(top_towns)

# ==================================
# Bar Chart — Top 10 Towns by Avg Sale Price
# ==================================

plt.figure(figsize=(10, 6))
plt.barh(
    top_towns['Town'],
    top_towns['Sale Amount']
)
plt.title("Top 10 Towns by Average Sale Price")
plt.xlabel("Average Sale Amount")
plt.ylabel("Town")
plt.gca().invert_yaxis()  # Highest at the top
plt.tight_layout()
plt.show()


"""""
 Insight:
Certain towns consistently exhibit significantly higher average sale prices,
indicating stronger demand or higher property values in these locations.

Business implication:
These towns may represent premium investment opportunities or priority markets
for high-end property listings and advisory services.
]
 """

# ===============================
# Summary statistics
# ===============================


print(df['price_to_value_ratio'].describe())

# =================================
# Distribution Plot
# ================================

plt.figure(figsize=(8, 5))
plt.hist(df['price_to_value_ratio'], bins=50)
plt.title("Distribution of Price-to-Assessed-Value Ratio")
plt.xlabel("Price / Assessed Value")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# =================================
# Outlier Handling
# ================================

lower = df['price_to_value_ratio'].quantile(0.01)
upper = df['price_to_value_ratio'].quantile(0.99)

df_filtered = df[
    (df['price_to_value_ratio'] >= lower) &
    (df['price_to_value_ratio'] <= upper)
]

print("Original size:", df.shape)
print("Filtered size:", df_filtered.shape)

# ================================
# Re-check After Cleaning
# ================================

plt.figure(figsize=(8, 5))
plt.hist(df_filtered['price_to_value_ratio'], bins=50)
plt.title("Filtered Price-to-Value Ratio Distribution (1–99%)")
plt.xlabel("Price / Assessed Value")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

"""""
Insight:
Most properties transact close to their assessed values, with a noticeable
right-skew indicating that a subset of properties sell at significant premiums.

Business implication:
Premium sales may reflect competitive markets, unique property attributes,
or under-assessment. Identifying these cases helps investors target
high-performing segments and assess valuation accuracy.

"""
# -------------------------------
# PORTFOLIO NOTE
# -------------------------------
# outputs/figures/price_to_value_distribution.png

