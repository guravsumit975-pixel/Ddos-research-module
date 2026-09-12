"""Analysis utilities for the cybersecurity attacks CSV dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DATASET = Path(__file__).with_name("cybersecurity_attacks.csv")


def load_data(path: str | Path = DEFAULT_DATASET) -> pd.DataFrame:
    """Load the dataset and normalize dates and numeric columns."""
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()

    if "Timestamp" in data.columns:
        data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")

    numeric_columns = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    return data


def dataset_summary(data: pd.DataFrame) -> dict[str, Any]:
    """Return high-level quality and distribution metrics."""
    target = data.get("Attack Type", pd.Series(dtype="object"))
    has_dates = "Timestamp" in data and data["Timestamp"].notna().any()
    return {
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_values": int(data.isna().sum().sum()),
        "attack_types": target.value_counts(dropna=False).to_dict(),
        "date_range": {
            "start": data["Timestamp"].min().isoformat() if has_dates else None,
            "end": data["Timestamp"].max().isoformat() if has_dates else None,
        },
    }


def category_counts(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return sorted counts for a categorical column."""
    if column not in data.columns:
        raise ValueError(f"Unknown column: {column}")
    return data[column].fillna("Unknown").value_counts().rename_axis(column).reset_index(name="count")


def estimate_operational_impact(
    data: pd.DataFrame,
    severity_assumptions: dict[str, dict[str, float]],
    attack_multipliers: dict[str, float],
    business_cost_per_hour: float,
    response_team_hourly_rate: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate incidents, downtime, and recovery cost from log events.

    Event rows are converted to expected incident counts before estimating
    impact. This avoids treating every telemetry row as a separate incident.
    """
    required = {"Attack Type", "Severity Level"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    assumptions = (
        pd.DataFrame.from_dict(severity_assumptions, orient="index")
        .rename_axis("Severity Level")
        .reset_index()
    )
    events = (
        data.assign(
            **{
                "Attack Type": data["Attack Type"].fillna("Unknown").astype(str),
                "Severity Level": data["Severity Level"].fillna("Unknown").astype(str),
            }
        )
        .groupby(["Attack Type", "Severity Level"], dropna=False)
        .size()
        .reset_index(name="Log events")
    )
    detail = events.merge(assumptions, on="Severity Level", how="left")
    if detail[["events_per_incident", "downtime_hours", "response_hours"]].isna().any().any():
        unknown_severities = detail.loc[
            detail["events_per_incident"].isna(), "Severity Level"
        ].unique()
        raise ValueError(f"Missing severity assumptions for: {', '.join(unknown_severities)}")

    detail["Attack multiplier"] = detail["Attack Type"].map(attack_multipliers).fillna(1.0)
    detail["Estimated incidents"] = detail["Log events"] / detail["events_per_incident"]
    detail["Downtime hours"] = (
        detail["Estimated incidents"] * detail["downtime_hours"] * detail["Attack multiplier"]
    )
    detail["Incident-response hours"] = (
        detail["Estimated incidents"] * detail["response_hours"] * detail["Attack multiplier"]
    )
    detail["Business downtime cost"] = detail["Downtime hours"] * business_cost_per_hour
    detail["Response cost"] = (
        detail["Incident-response hours"] * response_team_hourly_rate
    )
    detail["Recovery cost"] = detail["Business downtime cost"] + detail["Response cost"]

    totals = {
        "log_events": float(detail["Log events"].sum()),
        "estimated_incidents": float(detail["Estimated incidents"].sum()),
        "downtime_hours": float(detail["Downtime hours"].sum()),
        "incident_response_hours": float(detail["Incident-response hours"].sum()),
        "recovery_cost": float(detail["Recovery cost"].sum()),
    }
    return detail, totals


def monthly_attack_trends(data: pd.DataFrame) -> pd.DataFrame:
    """Return attack counts grouped by calendar month and attack type."""
    required = {"Timestamp", "Attack Type"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    trends = data.dropna(subset=["Timestamp"]).copy()
    trends["month"] = trends["Timestamp"].dt.to_period("M").astype(str)
    return trends.groupby(["month", "Attack Type"], dropna=False).size().reset_index(name="count")


def filter_attacks(
    data: pd.DataFrame,
    *,
    attack_type: str | None = None,
    severity: str | None = None,
    protocol: str | None = None,
    network_segment: str | None = None,
) -> pd.DataFrame:
    """Filter records using any combination of common investigation fields."""
    filters = {
        "Attack Type": attack_type,
        "Severity Level": severity,
        "Protocol": protocol,
        "Network Segment": network_segment,
    }
    result = data
    for column, value in filters.items():
        if value is not None:
            if column not in result.columns:
                raise ValueError(f"Unknown column: {column}")
            result = result[result[column].astype("string").str.casefold() == value.casefold()]
    return result.copy()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize cybersecurity attack data.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--count-column", default="Attack Type")
    parser.add_argument("--trends", action="store_true", help="Print monthly attack trends.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    data = load_data(args.csv)
    print(dataset_summary(data))
    print(f"\nCounts by {args.count_column}:")
    print(category_counts(data, args.count_column).to_string(index=False))
    if args.trends:
        print("\nMonthly trends:")
        print(monthly_attack_trends(data).to_string(index=False))


if __name__ == "__main__":
    main()