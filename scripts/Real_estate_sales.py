import pandas as pd
import os



'''Business Objective

Analyze historical real estate sales to understand pricing trends, high-value property segments, 
regional performance, and market behavior to support investment and sales decisions.

🔑 Key Business Questions

How have property prices changed over time?

Which property types generate the highest revenue?

Which locations perform best?

Are there seasonal trends in property sales?

What factors influence higher sale prices?'''


# =====================================
# Load Data Set Locally
# =====================================



#  Confirm working directory
# print("Working directory:", os.getcwd())

#  Force-create directories
BASE_DIR = os.getcwd()
PROCESSED_DIR = os.path.join(BASE_DIR, "../data", "processed")

# print("Creating directory:", PROCESSED_DIR)
# os.makedirs(PROCESSED_DIR, exist_ok=True)


df = pd.read_excel(r"C:\Users\USER\Downloads\DATASET FOLDER\Mid-size Real Estate Investment & Advisory Firm\data\Real_Estate_Sales.xlsx")

# print(os.getcwd())
# print(df.head())
# print(df.info())

# =======================
# Convert Data Types
# =======================


# -------------------------------
# 3. Convert Date column to datetime
# -------------------------------
df['Date Recorded'] = pd.to_datetime(
    df['Date Recorded'],
    errors='coerce'   # invalid dates become NaT (safe for analysis)
)

# -------------------------------
# 4. Create time-based features
# -------------------------------
df['year'] = df['Date Recorded'].dt.year
df['month'] = df['Date Recorded'].dt.month

# -------------------------------
# 5. Ensure numeric columns are numeric
# -------------------------------
numeric_columns = [
    'Assessed Value',
    'Sale Amount',
    'Sales Ratio'
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# -------------------------------
# 6. Convert categorical columns to string
# (keeps missing values intact)
# -------------------------------
categorical_columns = [
    'Town',
    'Address',
    'Property Type',
    'Residential Type',
    'Non Use Code',
    'Location'
]

for col in categorical_columns:
    df[col] = df[col].astype('string')

# -------------------------------
# 7. Final data type check
# -------------------------------
print("\nAfter conversion:")
print(df.dtypes)

# -------------------------------
# 8. Quick validation
# -------------------------------
print("\nMissing values after conversion:")
print(df.isnull().sum())

df['year'] = df['year'].astype('Int64')
df['month'] = df['month'].astype('Int64')

# ========================
# : Drop Low-Value Columns
# ========================

df = df.drop(columns=['Assessor Remarks', 'OPM remarks'])

# ========================
# : Remove Invalid Sales
# ========================

df = df[df['Sale Amount'] > 0]
df = df[df['Assessed Value'] > 0]

# ========================
# : Feature Engineering
# ========================

df['price_to_value_ratio'] = df['Sale Amount'] / df['Assessed Value']


# ========================
# : Save Clean Data
# ========================

df.to_csv(
    "data/processed/cleaned_real_estate_sales.csv",
    index=False
)



output_dir = "../data/processed"
os.makedirs(output_dir, exist_ok=True)

df.to_csv(
    os.path.join(output_dir, "cleaned_real_estate_sales.csv"),
    index=False
)


df.info()

