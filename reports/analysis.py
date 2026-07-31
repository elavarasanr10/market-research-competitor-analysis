"""
Market Research & Competitor Analysis - Analysis File
-------------------------------------------------------
Reproduces the full analysis behind the Market Research & Competitor
Analysis Report: industry benchmarking, SWOT-supporting aggregates,
and the two derived KPIs (Competitive Position Index, Market Opportunity Score).

Usage:
    python analysis.py
Requires:
    pandas
"""

import pandas as pd

DATA_PATH = "data/market_competitor_dataset.csv"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def industry_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Average share, growth, satisfaction, and brand awareness per industry."""
    return (
        df.groupby("Industry")
        .agg(
            avg_market_share=("Market Share %", "mean"),
            avg_growth_rate=("Growth Rate %", "mean"),
            avg_satisfaction=("Customer Satisfaction Score", "mean"),
            avg_brand_awareness=("Brand Awareness Score", "mean"),
            company_count=("Company Name", "count"),
        )
        .round(1)
        .sort_values("avg_growth_rate", ascending=False)
    )


def top_companies(df: pd.DataFrame, metric: str, n: int = 8) -> pd.Series:
    """Top N companies by a given metric, averaged across their rows."""
    return df.groupby("Company Name")[metric].mean().sort_values(ascending=False).head(n).round(1)


def feedback_breakdown(df: pd.DataFrame) -> pd.Series:
    return df["Customer Feedback Category"].value_counts()


def weakness_breakdown(df: pd.DataFrame) -> pd.Series:
    return df["Weakness Area"].value_counts()


def advantage_breakdown(df: pd.DataFrame) -> pd.Series:
    return df["Competitive Advantage"].value_counts()


def add_competitive_position_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    CPI = (Market Share % * 0.40) + (Satisfaction rescaled to 0-100 * 0.30) + (Growth Rate % * 0.30)
    """
    df = df.copy()
    satisfaction_0_100 = df["Customer Satisfaction Score"] * 20
    df["Competitive Position Index"] = (
        df["Market Share %"] * 0.40
        + satisfaction_0_100 * 0.30
        + df["Growth Rate %"] * 0.30
    ).round(1)
    return df


def add_market_opportunity_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOS = (percentile rank of Growth Rate % * 0.50)
        + ((100 - percentile rank of Brand Awareness Score) * 0.50)
    """
    df = df.copy()
    growth_pct_rank = df["Growth Rate %"].rank(pct=True) * 100
    brand_pct_rank = df["Brand Awareness Score"].rank(pct=True) * 100
    df["Market Opportunity Score"] = (
        growth_pct_rank * 0.50 + (100 - brand_pct_rank) * 0.50
    ).round(1)
    return df


def top_opportunities(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    df = add_market_opportunity_score(df)
    cols = ["Company Name", "Industry", "Growth Rate %", "Brand Awareness Score", "Market Opportunity Score"]
    return df.sort_values("Market Opportunity Score", ascending=False)[cols].head(n)


def main():
    df = load_data()
    df = add_competitive_position_index(df)
    df = add_market_opportunity_score(df)

    print("=== Industry Benchmark ===")
    print(industry_benchmark(df), "\n")

    print("=== Top Companies by Market Share % ===")
    print(top_companies(df, "Market Share %"), "\n")

    print("=== Top Companies by Growth Rate % ===")
    print(top_companies(df, "Growth Rate %"), "\n")

    print("=== Top Companies by Competitive Position Index ===")
    print(top_companies(df, "Competitive Position Index"), "\n")

    print("=== Customer Feedback Breakdown ===")
    print(feedback_breakdown(df), "\n")

    print("=== Weakness Area Breakdown ===")
    print(weakness_breakdown(df), "\n")

    print("=== Competitive Advantage Breakdown ===")
    print(advantage_breakdown(df), "\n")

    print("=== Top 10 Market Opportunities (high growth, low brand awareness) ===")
    print(top_opportunities(df), "\n")

    # Save an enriched CSV with both derived KPIs for dashboard use
    df.to_csv("data/market_competitor_dataset_enriched.csv", index=False)
    print("Saved enriched dataset with CPI and MOS to data/market_competitor_dataset_enriched.csv")


if __name__ == "__main__":
    main()
