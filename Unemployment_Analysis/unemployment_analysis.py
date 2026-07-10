"""Unemployment rate analysis for internship project.

This script loads unemployment data from a ZIP archive, cleans it,
explores national and area-level trends, evaluates Covid-19 impact,
and exports professional charts and summary findings.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DATA_FILENAME = "Unemployment in India.csv"


def load_unemployment_data(zip_path: Path, filename: str = DATA_FILENAME) -> pd.DataFrame:
    """Load unemployment data from a ZIP archive."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(filename) as raw:
            df = pd.read_csv(raw)

    df.columns = [col.strip() for col in df.columns]
    return df


def clean_unemployment_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw unemployment data and normalize key fields."""
    df = df.copy()
    df = df.loc[:, df.columns.notna()]

    expected_columns = [
        "Region",
        "Date",
        "Frequency",
        "Estimated Unemployment Rate (%)",
        "Estimated Employed",
        "Estimated Labour Participation Rate (%)",
        "Area",
    ]
    if not set(expected_columns).issubset(df.columns):
        missing = set(expected_columns) - set(df.columns)
        raise ValueError(f"Required columns missing from data: {sorted(missing)}")

    df["Region"] = df["Region"].astype(str).str.strip()
    df["Area"] = df["Area"].astype(str).str.strip()
    df["Frequency"] = df["Frequency"].astype(str).str.strip()

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["Estimated Unemployment Rate (%)"] = pd.to_numeric(
        df["Estimated Unemployment Rate (%)"], errors="coerce"
    )
    df["Estimated Employed"] = pd.to_numeric(df["Estimated Employed"], errors="coerce")
    df["Estimated Labour Participation Rate (%)"] = pd.to_numeric(
        df["Estimated Labour Participation Rate (%)"], errors="coerce"
    )

    df = df.dropna(subset=["Region", "Date", "Area", "Estimated Unemployment Rate (%)"])
    df = df.sort_values(by=["Date", "Region", "Area"]).reset_index(drop=True)
    return df


def build_summary_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build summary tables for national, area, and region analysis."""
    national_trend = (
        df.groupby("Date")["Estimated Unemployment Rate (%)"].mean().rename("National Unemployment Rate")
    )

    area_trend = (
        df.groupby(["Date", "Area"])["Estimated Unemployment Rate (%)"].mean().unstack()
    )

    region_avg = (
        df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values(ascending=False)
    )

    seasonality = (
        df.assign(Month=df["Date"].dt.month_name())
        .groupby(["Month", "Area"])["Estimated Unemployment Rate (%)"].mean()
        .unstack()
    )

    return {
        "national_trend": national_trend,
        "area_trend": area_trend,
        "region_avg": region_avg,
        "seasonality": seasonality,
    }


def compute_covid_impact(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pre- and post-Covid unemployment changes."""
    covid_start = pd.Timestamp("2020-03-01")
    baseline = df[df["Date"] < covid_start].groupby("Date")["Estimated Unemployment Rate (%)"].mean()
    covid_period = df[df["Date"] >= covid_start].groupby("Date")["Estimated Unemployment Rate (%)"].mean()

    summary = pd.DataFrame(
        {
            "Pre-Covid Mean Rate": [baseline.mean()] if not baseline.empty else [np.nan],
            "Covid Period Mean Rate": [covid_period.mean()] if not covid_period.empty else [np.nan],
            "Absolute Change": [covid_period.mean() - baseline.mean()] if not baseline.empty and not covid_period.empty else [np.nan],
            "Relative Change (%)": [
                100 * (covid_period.mean() - baseline.mean()) / baseline.mean()
                if baseline.mean() != 0
                else np.nan
            ],
        }
    )
    summary.index = ["Covid Impact Summary"]
    return summary


def plot_trends(
    national_trend: pd.Series,
    area_trend: pd.DataFrame,
    seasonality: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save professional trend charts to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    fig, ax = plt.subplots(figsize=(12, 6))
    national_trend.plot(ax=ax, marker="o", linestyle="-", color="#2c3e50")
    ax.set_title("National Average Unemployment Rate (Monthly)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.xaxis.set_tick_params(rotation=45)
    fig.tight_layout()
    fig.savefig(output_dir / "national_unemployment_trend.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    area_trend.plot(ax=ax, marker="o")
    ax.set_title("Rural vs Urban Unemployment Rate (Monthly Average)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.xaxis.set_tick_params(rotation=45)
    ax.legend(title="Area")
    fig.tight_layout()
    fig.savefig(output_dir / "rural_urban_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    seasonality.plot(kind="bar", ax=ax)
    ax.set_title("Monthly Unemployment Pattern by Area")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Unemployment Rate (%)")
    ax.legend(title="Area")
    fig.tight_layout()
    fig.savefig(output_dir / "seasonal_pattern.png", dpi=180)
    plt.close(fig)


def plot_covid_impact(df: pd.DataFrame, output_dir: Path) -> None:
    """Plot Covid-19 period unemployment changes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    period_trend = (
        df.groupby("Date")["Estimated Unemployment Rate (%)"].mean()
    )

    covid_start = pd.Timestamp("2020-03-01")
    fig, ax = plt.subplots(figsize=(12, 6))
    period_trend.plot(ax=ax, marker="o", linestyle="-")
    ax.axvspan(covid_start, period_trend.index.max(), color="#e74c3c", alpha=0.15)
    ax.set_title("Unemployment Rate Before and During Early Covid-19")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.xaxis.set_tick_params(rotation=45)
    ax.text(
        covid_start,
        period_trend.max() * 0.95,
        "Covid-19 period",
        color="#c0392b",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "covid19_impact.png", dpi=180)
    plt.close(fig)


def summarize_findings(df: pd.DataFrame, summary_tables: dict[str, pd.DataFrame]) -> None:
    """Print summary findings that can be cited in a report or CV."""
    national_trend = summary_tables["national_trend"]
    area_trend = summary_tables["area_trend"]
    region_avg = summary_tables["region_avg"]
    seasonality = summary_tables["seasonality"]

    print("=== Unemployment Analysis Summary ===")
    print(f"Dataset period: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Regions covered: {df['Region'].nunique()}")
    print(f"Area types: {', '.join(sorted(df['Area'].unique()))}")

    print("\nTop 5 regions with highest average unemployment rate:")
    print(region_avg.head(5).to_string())

    print("\nTop 5 regions with lowest average unemployment rate:")
    print(region_avg.tail(5).to_string())

    print("\nNational unemployment rate trend sample:")
    print(national_trend.round(2).to_string())

    print("\nSeasonal pattern summary by month:")
    print(seasonality.round(2).to_string())

    print("\nCharts generated in the output directory specified by the script.")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a professional unemployment analysis from the India unemployment dataset."
    )
    parser.add_argument(
        "--data-zip",
        type=Path,
        default=Path.cwd() / "archive (3).zip",
        help="Path to the ZIP archive containing the unemployment CSV data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / "analysis_output",
        help="Directory where charts and output summaries are saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if not args.data_zip.exists():
        alternative = Path("C:/Users/HP/Downloads/archive (3).zip")
        if alternative.exists():
            args.data_zip = alternative
        else:
            raise FileNotFoundError(
                f"Could not locate the ZIP archive. Provide --data-zip or place the file in {Path.cwd()}.")

    raw_df = load_unemployment_data(args.data_zip)
    df = clean_unemployment_data(raw_df)
    summary_tables = build_summary_tables(df)
    covid_summary = compute_covid_impact(df)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    covid_summary_path = args.output_dir / "covid_summary.csv"
    covid_summary.to_csv(covid_summary_path)

    plot_trends(
        national_trend=summary_tables["national_trend"],
        area_trend=summary_tables["area_trend"],
        seasonality=summary_tables["seasonality"],
        output_dir=args.output_dir,
    )
    plot_covid_impact(df, output_dir=args.output_dir)
    summarize_findings(df, summary_tables)

    print(f"\nCovid-19 impact metrics written to: {covid_summary_path}")
    print(f"Images saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
