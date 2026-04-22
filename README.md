# Real Estate Market Analysis and Dashboard

An end-to-end analytics project for a mid-sized real estate investment and advisory firm. The repository combines data preparation, exploratory analysis, segment-level market evaluation, baseline price modeling, and an interactive Streamlit dashboard for exploring transaction behavior across towns and residential property categories.

## Business Goal

The project is designed to support investment and advisory decisions by answering questions such as:

- How have average property prices changed over time?
- Which towns consistently command stronger pricing power?
- Which residential segments sell at a premium relative to assessed value?
- Which features are most useful for predicting sale amount?

## Project Workflow

1. Load raw real estate sales data from Excel.
2. Clean data types and remove invalid sales.
3. Engineer time-based and valuation features such as `year`, `month`, and `price_to_value_ratio`.
4. Explore trends, distributions, and town-level performance.
5. Compare residential segments and premium town-segment combinations.
6. Train baseline regression models for sale price prediction.
7. Deliver the cleaned dataset and insights through a Streamlit dashboard.

## Dataset

- Source: public real estate transaction records
- Scale: 1,039,992 transactions
- Expected local raw file: `data/raw/Real_Estate_Sales.xlsx`
- Expected local processed file: `data/processed/cleaned_real_estate_sales.csv`
- Repository note: large dataset files are intentionally not committed to GitHub because they exceed GitHub's standard file size limits

Main fields used in the analysis:

- `Sale Amount`
- `Assessed Value`
- `Property Type`
- `Residential Type`
- `Town`
- `Date Recorded`
- `List Year`
- `Sales Ratio`

## Dashboard Highlights

The dashboard in `dashboard/app.py` reads the cleaned CSV and provides:

- Sidebar filters for year, town, property type, residential type, and price-to-value ratio
- KPI cards for transactions, average sale, median sale, average price-to-value ratio, and active towns
- Trend analysis showing average and median pricing over time
- Scatter analysis comparing assessed value to sale amount
- Distribution and segment views for pricing efficiency
- Rankings for top towns and premium town plus residential-type niches
- CSV export for the currently filtered dataset

## Repository Structure

```text
data/
  raw/
  processed/
dashboard/
  app.py
output/
  figures/
  model/
scripts/
  EDA.py
  Real_estate_sales.py
  modeling.py
  segment_analysis.py
requirements.txt
README.md
```

## Analysis Scripts

- `scripts/Real_estate_sales.py` cleans the raw Excel dataset and creates the processed CSV used by the rest of the project.
- `scripts/EDA.py` explores pricing trends, top towns by average sale price, and price-to-value ratio distributions.
- `scripts/segment_analysis.py` compares market efficiency across residential segments, towns, and town-segment niches.
- `scripts/modeling.py` trains baseline `LinearRegression` and `RandomForestRegressor` models to estimate `Sale Amount`.

## Example Outputs

The repository already includes sample charts under `output/figures/`, including:

- average sale price over time
- top towns by price efficiency
- price-to-assessed-value distributions
- average price-to-value ratio by residential segment

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

Run the analysis pipeline manually:

```bash
python scripts/Real_estate_sales.py
python scripts/EDA.py
python scripts/segment_analysis.py
python scripts/modeling.py
```

## Important Note

`scripts/Real_estate_sales.py` currently contains a machine-specific absolute path to the raw Excel file. If you want to rerun the cleaning step on another machine, update that path to match your local project location before executing the script.

The raw Excel file and cleaned CSV are kept local and are not committed to this repository because they are too large for a standard GitHub push. After cloning the repo, place the dataset files in `data/raw/` and `data/processed/` before running the full pipeline or dashboard.

## Tech Stack

- Python
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- Streamlit
- Plotly
- openpyxl
- joblib
