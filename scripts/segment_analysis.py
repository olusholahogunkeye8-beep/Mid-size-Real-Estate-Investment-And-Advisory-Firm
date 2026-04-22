import pandas as pd
import matplotlib.pyplot as plt
import os

print("Working directory:", os.getcwd())

df = pd.read_csv(
    "../data/processed/cleaned_real_estate_sales.csv"
)

print(df.shape)

# =================================
# Aggregate by Residential Type
# ================================

segment_perf = (
    df
    .groupby('Residential Type', dropna=True)['price_to_value_ratio']
    .mean()
    .sort_values(ascending=False)
)

print(segment_perf)
# ============================
# Quick Sanity Check
# ============================

segment_counts = (
    df
    .groupby('Residential Type')['price_to_value_ratio']
    .count()
    .sort_values(ascending=False)
)

print(segment_counts)

# ============================
# Visualize Segment Performance
# ============================

plt.figure(figsize=(9, 5))
segment_perf.plot(kind='bar')
plt.title("Average Price-to-Assessed-Value Ratio by Residential Type")
plt.xlabel("Residential Type")
plt.ylabel("Avg Price / Assessed Value")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()


"""
Insight:
Residential property performance varies notably by type, with certain categories
consistently selling above assessed value.

Business implication:
Targeting high-performing residential segments allows investors to prioritize
assets with stronger pricing power and potentially higher returns.

"""

# ============================
# Average Price Efficiency by Town
# ============================

town_perf = (
    df
    .groupby('Town')['price_to_value_ratio']
    .mean()
    .sort_values(ascending=False)
)

print(town_perf.head(10))


# ============================
# Add Transaction Volume
# ============================

town_counts = (
    df
    .groupby('Town')['price_to_value_ratio']
    .count()
    .sort_values(ascending=False)
)

print(town_counts.head(10))


# =================================
# Combine Performance + Volume
# ================================

town_summary = (
    df
    .groupby('Town')
    .agg(
        avg_price_ratio=('price_to_value_ratio', 'mean'),
        transactions=('price_to_value_ratio', 'count')
    )
    .reset_index()
)

# Filter for meaningful volume
town_summary = town_summary[town_summary['transactions'] >= 100]

top_towns = town_summary.sort_values(
    'avg_price_ratio', ascending=False
).head(10)

print(top_towns)

# =================================
# Visualize Top Towns
# ================================

plt.figure(figsize=(10, 6))
plt.barh(
    top_towns['Town'],
    top_towns['avg_price_ratio']
)
plt.xlabel("Average Price / Assessed Value")
plt.title("Top Towns by Price Efficiency (≥100 Sales)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

"""
Insight:
Certain towns consistently exhibit higher price-to-assessed-value ratios,
indicating stronger demand and pricing power in these markets.

Business implication:
Focusing acquisition and advisory efforts in these high-performing towns
can improve investment returns and strengthen market positioning.

"""
# ====================================
# Build the Town × Residential Table
# ===================================

town_res_segment = (
    df
    .groupby(['Town', 'Residential Type'])
    .agg(
        avg_price_ratio=('price_to_value_ratio', 'mean'),
        transactions=('price_to_value_ratio', 'count')
    )
    .reset_index()
)


# ============================
# Filter for Reliability
# ============================

town_res_segment = town_res_segment[
    town_res_segment['transactions'] >= 50
]
# ======================================
# Identify Top Performing Niches
# ======================================

top_niches = (
    town_res_segment
    .sort_values('avg_price_ratio', ascending=False)
    .head(10)
)

print(top_niches)

# ===================================
# Visualize the Niches
# ===================================

plt.figure(figsize=(10, 6))
plt.barh(
    top_niches['Town'] + " — " + top_niches['Residential Type'],
    top_niches['avg_price_ratio']
)
plt.xlabel("Average Price / Assessed Value")
plt.title("Top Town × Residential Type Premium Segments")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

"""
Insight:
Premium pricing is concentrated in specific town and residential-type combinations,
rather than being uniformly distributed across markets.

Business implication:
Targeting these high-performing niches enables investors to focus on segments
with the strongest pricing power, improving return potential and capital efficiency.

"""


# ===================================
#PORTFOLIO TASK
# outputs/figures/top_town_residential_niches.png
# ===================================


# =====================================
# EXECUTIVE SUMMARY
# ====================================

"""
Executive Summary:
Analysis of real estate sales data reveals that pricing premiums are not evenly
distributed across the market. Instead, higher price-to-assessed-value ratios
are concentrated within specific residential property types and town-level niches.

Certain towns demonstrate consistently stronger pricing power, particularly when
combined with select residential categories. These segments represent the most
attractive opportunities for targeted investment and advisory focus.

"""

# =====================================
# KEY FINDINGS
# ====================================

"""
Key Findings:
• Residential performance varies significantly by property type.
• A subset of towns consistently outperforms others in pricing efficiency.
• The highest premiums emerge from specific town–residential combinations,
  rather than from town-wide or category-wide trends alone.
• Extreme outliers can distort averages, making robust filtering essential
  for accurate market interpretation.

"""
# ====================================
# INVESTOR IMPLICATIONS
# ====================================

"""
Investor Implications:
• Capital allocation should prioritize high-performing town–residential niches
  rather than broad market exposure.
• Premium segments may justify higher acquisition prices due to stronger demand
  and pricing power.
• Underperforming segments may indicate opportunities for value-driven or
  repositioning strategies.

"""

# ====================================
#
# =============================
