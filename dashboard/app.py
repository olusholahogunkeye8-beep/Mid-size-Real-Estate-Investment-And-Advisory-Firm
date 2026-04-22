from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "cleaned_real_estate_sales.csv"
)
MAX_HISTOGRAM_POINTS = 75_000
MAX_SCATTER_POINTS = 5_000


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
        parse_dates=["Date Recorded"],
    )

    text_columns = [
        "Town",
        "Address",
        "Property Type",
        "Residential Type",
        "Non Use Code",
        "Location",
    ]
    numeric_columns = [
        "Assessed Value",
        "Sale Amount",
        "Sales Ratio",
        "List Year",
        "year",
        "month",
        "price_to_value_ratio",
    ]

    for column in text_columns:
        if column in df.columns:
            df[column] = df[column].fillna("Unknown")

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(
        subset=["Sale Amount", "Assessed Value", "price_to_value_ratio", "year"]
    ).copy()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].fillna(0).astype(int)
    df["Residential Type"] = df["Residential Type"].replace("nan", "Unknown")

    return df


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #1f2933;
            --sand: #f6efe6;
            --teal: #0f766e;
            --terracotta: #c86b41;
            --mist: #edf4f2;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(200, 107, 65, 0.10), transparent 28%),
                linear-gradient(180deg, #fbf8f3 0%, #ffffff 52%, #eef5f4 100%);
        }

        h1, h2, h3 {
            font-family: Georgia, "Times New Roman", serif;
            color: var(--ink);
        }

        .dashboard-hero {
            padding: 1.4rem 1.5rem;
            border-radius: 22px;
            background: linear-gradient(135deg, #143b33 0%, #1f5a4d 55%, #c86b41 100%);
            color: #ffffff;
            box-shadow: 0 18px 44px rgba(20, 59, 51, 0.18);
            margin-bottom: 1.25rem;
        }

        .dashboard-hero p {
            margin: 0.4rem 0 0;
            max-width: 52rem;
            line-height: 1.5;
        }

        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(15, 118, 110, 0.16);
            padding: 0.9rem 1rem;
            border-radius: 18px;
            box-shadow: 0 8px 24px rgba(15, 118, 110, 0.08);
        }

        div[data-testid="stMetricLabel"] {
            color: #49616a;
        }

        .section-note {
            color: #51636b;
            margin-top: -0.25rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_currency(value: float) -> str:
    if pd.isna(value):
        return "-"
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.1f}K"
    return f"${value:,.0f}"


def apply_filters(
    df: pd.DataFrame,
    year_range: tuple[int, int],
    towns: list[str],
    property_types: list[str],
    residential_types: list[str],
    ratio_range: tuple[float, float],
) -> pd.DataFrame:
    mask = df["year"].between(year_range[0], year_range[1])
    mask &= df["price_to_value_ratio"].between(ratio_range[0], ratio_range[1])

    if towns:
        mask &= df["Town"].isin(towns)
    if property_types:
        mask &= df["Property Type"].isin(property_types)
    if residential_types:
        mask &= df["Residential Type"].isin(residential_types)

    return df.loc[mask].copy()


def build_overview_tab(filtered_df: pd.DataFrame) -> None:
    yearly_summary = (
        filtered_df.groupby("year", as_index=False)
        .agg(
            avg_sale_amount=("Sale Amount", "mean"),
            median_sale_amount=("Sale Amount", "median"),
            transactions=("Sale Amount", "size"),
        )
        .sort_values("year")
    )

    fig_trend = px.line(
        yearly_summary,
        x="year",
        y=["avg_sale_amount", "median_sale_amount"],
        markers=True,
        labels={
            "year": "Year",
            "value": "Sale Amount",
            "variable": "Metric",
        },
        color_discrete_sequence=["#0f766e", "#c86b41"],
    )
    fig_trend.update_layout(
        title="Pricing Trend Over Time",
        legend_title_text="",
        yaxis_tickprefix="$",
        margin=dict(l=20, r=20, t=70, b=20),
    )

    st.plotly_chart(fig_trend, use_container_width=True)

    scatter_source = filtered_df.sample(
        n=min(len(filtered_df), MAX_SCATTER_POINTS),
        random_state=42,
    )
    fig_scatter = px.scatter(
        scatter_source,
        x="Assessed Value",
        y="Sale Amount",
        color="Residential Type",
        hover_data=["Town", "Property Type", "List Year"],
        opacity=0.58,
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig_scatter.update_layout(
        title="Assessed Value vs Sale Amount",
        xaxis_tickprefix="$",
        yaxis_tickprefix="$",
        legend_title_text="Residential Type",
        margin=dict(l=20, r=20, t=70, b=20),
    )

    st.plotly_chart(fig_scatter, use_container_width=True)


def build_efficiency_tab(filtered_df: pd.DataFrame) -> None:
    histogram_source = filtered_df
    if len(histogram_source) > MAX_HISTOGRAM_POINTS:
        histogram_source = histogram_source.sample(
            n=MAX_HISTOGRAM_POINTS,
            random_state=42,
        )

    fig_hist = px.histogram(
        histogram_source,
        x="price_to_value_ratio",
        nbins=45,
        color_discrete_sequence=["#0f766e"],
        opacity=0.85,
    )
    fig_hist.update_layout(
        title="Distribution of Price to Assessed Value Ratio",
        xaxis_title="Sale Amount / Assessed Value",
        yaxis_title="Transactions",
        margin=dict(l=20, r=20, t=70, b=20),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    segment_summary = (
        filtered_df.groupby("Residential Type", dropna=False, as_index=False)
        .agg(
            avg_ratio=("price_to_value_ratio", "mean"),
            transactions=("price_to_value_ratio", "size"),
            avg_sale_amount=("Sale Amount", "mean"),
        )
        .sort_values("avg_ratio", ascending=False)
    )

    fig_segments = px.bar(
        segment_summary,
        x="Residential Type",
        y="avg_ratio",
        color="avg_sale_amount",
        text="transactions",
        color_continuous_scale=["#d4e9e4", "#0f766e", "#143b33"],
        labels={
            "avg_ratio": "Avg Price to Value Ratio",
            "avg_sale_amount": "Avg Sale Amount",
        },
    )
    fig_segments.update_layout(
        title="Residential Segment Pricing Power",
        coloraxis_colorbar_title="Avg Sale",
        margin=dict(l=20, r=20, t=70, b=20),
    )
    st.plotly_chart(fig_segments, use_container_width=True)

    display_segments = segment_summary.copy()
    display_segments["avg_sale_amount"] = display_segments["avg_sale_amount"].map(
        format_currency
    )
    display_segments["avg_ratio"] = display_segments["avg_ratio"].round(3)
    st.dataframe(
        display_segments.rename(
            columns={
                "Residential Type": "Residential Type",
                "avg_ratio": "Avg Price/Value Ratio",
                "transactions": "Transactions",
                "avg_sale_amount": "Avg Sale Amount",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def build_market_tab(filtered_df: pd.DataFrame, min_transactions: int) -> None:
    town_summary = (
        filtered_df.groupby("Town", as_index=False)
        .agg(
            avg_price_ratio=("price_to_value_ratio", "mean"),
            transactions=("price_to_value_ratio", "size"),
            avg_sale_amount=("Sale Amount", "mean"),
        )
    )
    town_summary = town_summary[town_summary["transactions"] >= min_transactions]
    town_summary = town_summary.sort_values("avg_price_ratio", ascending=False).head(12)

    if town_summary.empty:
        st.info(
            "No towns meet the current minimum transaction threshold. Lower the filter in the sidebar."
        )
    else:
        fig_towns = px.bar(
            town_summary.sort_values("avg_price_ratio"),
            x="avg_price_ratio",
            y="Town",
            orientation="h",
            color="transactions",
            color_continuous_scale=["#f3d7c6", "#c86b41", "#7c3215"],
            labels={
                "avg_price_ratio": "Avg Price to Value Ratio",
                "transactions": "Transactions",
            },
        )
        fig_towns.update_layout(
            title=f"Top Towns by Pricing Efficiency ({min_transactions}+ sales)",
            margin=dict(l=20, r=20, t=70, b=20),
        )
        st.plotly_chart(fig_towns, use_container_width=True)

    niche_summary = (
        filtered_df.groupby(["Town", "Residential Type"], as_index=False)
        .agg(
            avg_price_ratio=("price_to_value_ratio", "mean"),
            transactions=("price_to_value_ratio", "size"),
            avg_sale_amount=("Sale Amount", "mean"),
        )
    )
    niche_summary = niche_summary[
        (niche_summary["Residential Type"] != "Unknown")
        & (niche_summary["transactions"] >= max(25, min_transactions // 2))
    ].copy()
    niche_summary["segment"] = (
        niche_summary["Town"] + " | " + niche_summary["Residential Type"]
    )
    top_niches = niche_summary.sort_values("avg_price_ratio", ascending=False).head(10)

    if top_niches.empty:
        st.info("No town and residential combinations match the current filters.")
        return

    fig_niches = px.bar(
        top_niches.sort_values("avg_price_ratio"),
        x="avg_price_ratio",
        y="segment",
        orientation="h",
        color="avg_sale_amount",
        text="transactions",
        color_continuous_scale=["#e6f3f1", "#0f766e", "#143b33"],
        labels={
            "avg_price_ratio": "Avg Price to Value Ratio",
            "avg_sale_amount": "Avg Sale Amount",
            "segment": "Town | Residential Type",
        },
    )
    fig_niches.update_layout(
        title="Premium Town and Residential Niches",
        margin=dict(l=20, r=20, t=70, b=20),
    )
    st.plotly_chart(fig_niches, use_container_width=True)

    display_niches = top_niches[
        ["segment", "avg_price_ratio", "transactions", "avg_sale_amount"]
    ].copy()
    display_niches["avg_price_ratio"] = display_niches["avg_price_ratio"].round(3)
    display_niches["avg_sale_amount"] = display_niches["avg_sale_amount"].map(
        format_currency
    )
    st.dataframe(
        display_niches.rename(
            columns={
                "segment": "Segment",
                "avg_price_ratio": "Avg Price/Value Ratio",
                "transactions": "Transactions",
                "avg_sale_amount": "Avg Sale Amount",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Real Estate Investment Dashboard",
        layout="wide",
    )
    inject_styles()

    if not DATA_PATH.exists():
        st.error(f"Dataset not found: {DATA_PATH}")
        return

    df = load_data()

    year_min = int(df["year"].min())
    year_max = int(df["year"].max())
    ratio_floor = float(df["price_to_value_ratio"].quantile(0.01))
    ratio_ceiling = float(df["price_to_value_ratio"].quantile(0.99))
    ratio_slider_min = round(max(0.0, ratio_floor), 2)
    ratio_slider_max = round(ratio_ceiling, 2)

    st.markdown(
        """
        <div class="dashboard-hero">
            <h1>Real Estate Investment Dashboard</h1>
            <p>
                Explore transaction volume, pricing power, and market inefficiencies
                across towns and residential segments using the cleaned project dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Filters")
        selected_years = st.slider(
            "Sale Year",
            min_value=year_min,
            max_value=year_max,
            value=(year_min, year_max),
        )
        selected_towns = st.multiselect(
            "Town",
            options=sorted(df["Town"].dropna().unique().tolist()),
            placeholder="All towns",
        )
        selected_property_types = st.multiselect(
            "Property Type",
            options=sorted(df["Property Type"].dropna().unique().tolist()),
            placeholder="All property types",
        )
        selected_residential_types = st.multiselect(
            "Residential Type",
            options=sorted(df["Residential Type"].dropna().unique().tolist()),
            placeholder="All residential types",
        )
        selected_ratio_range = st.slider(
            "Price to Value Ratio",
            min_value=ratio_slider_min,
            max_value=ratio_slider_max,
            value=(ratio_slider_min, ratio_slider_max),
            step=0.05,
        )
        st.caption("Ratio filter is trimmed to the 1st-99th percentile range to keep outliers from stretching the control.")
        min_transactions = st.slider(
            "Minimum Transactions for Town Charts",
            min_value=25,
            max_value=500,
            value=100,
            step=25,
        )

    filtered_df = apply_filters(
        df,
        selected_years,
        selected_towns,
        selected_property_types,
        selected_residential_types,
        selected_ratio_range,
    )

    if filtered_df.empty:
        st.warning("No records match the current filters. Widen the sidebar selections.")
        return

    st.markdown(
        '<p class="section-note">Interactive views update instantly as you refine the market slice.</p>',
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(5)
    metric_columns[0].metric("Transactions", f"{len(filtered_df):,}")
    metric_columns[1].metric(
        "Average Sale",
        format_currency(filtered_df["Sale Amount"].mean()),
    )
    metric_columns[2].metric(
        "Median Sale",
        format_currency(filtered_df["Sale Amount"].median()),
    )
    metric_columns[3].metric(
        "Avg Price/Value",
        f"{filtered_df['price_to_value_ratio'].mean():.3f}",
    )
    metric_columns[4].metric("Active Towns", f"{filtered_df['Town'].nunique():,}")

    tab_overview, tab_efficiency, tab_market = st.tabs(
        ["Overview", "Market Efficiency", "Premium Segments"]
    )

    with tab_overview:
        build_overview_tab(filtered_df)

    with tab_efficiency:
        build_efficiency_tab(filtered_df)

    with tab_market:
        build_market_tab(filtered_df, min_transactions)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download filtered dataset",
        data=csv_bytes,
        file_name="filtered_real_estate_sales.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
