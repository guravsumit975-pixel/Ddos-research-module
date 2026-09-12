"""Estimated financial-loss model for the cybersecurity attack dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis_module import DEFAULT_DATASET, load_data, estimate_operational_impact


DEFAULT_SEVERITY_ASSUMPTIONS = {
    "High": {
        "events_per_incident": 25.0,
        "downtime_hours": 8.0,
        "response_hours": 12.0,
        "legal_compliance_cost": 415_000.0,
        "notification_cost": 207_500.0,
        "remediation_cost": 996_000.0,
    },
    "Medium": {
        "events_per_incident": 50.0,
        "downtime_hours": 4.0,
        "response_hours": 6.0,
        "legal_compliance_cost": 166_000.0,
        "notification_cost": 83_000.0,
        "remediation_cost": 415_000.0,
    },
    "Low": {
        "events_per_incident": 100.0,
        "downtime_hours": 1.0,
        "response_hours": 2.0,
        "legal_compliance_cost": 41_500.0,
        "notification_cost": 20_750.0,
        "remediation_cost": 83_000.0,
    },
}
DEFAULT_ATTACK_MULTIPLIERS = {"DDoS": 1.2, "Intrusion": 1.1, "Malware": 1.0}
DEFAULT_BUSINESS_COST_PER_HOUR = 830_000.0
DEFAULT_RESPONSE_TEAM_HOURLY_RATE = 14_525.0


def estimate_financial_loss(
    data: pd.DataFrame,
    *,
    severity_assumptions: dict[str, dict[str, float]] | None = None,
    attack_multipliers: dict[str, float] | None = None,
    business_cost_per_hour: float = DEFAULT_BUSINESS_COST_PER_HOUR,
    response_team_hourly_rate: float = DEFAULT_RESPONSE_TEAM_HOURLY_RATE,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate potential loss from log events and return detail plus totals.

    Every row is treated as a log event. Events are first normalized into
    expected incidents using ``events_per_incident``. The financial estimate
    then combines operational impact with severity-based legal, notification,
    and remediation costs. These are planning assumptions, not realized loss.
    """
    assumptions = severity_assumptions or DEFAULT_SEVERITY_ASSUMPTIONS
    multipliers = attack_multipliers or DEFAULT_ATTACK_MULTIPLIERS
    detail, operational_totals = estimate_operational_impact(
        data,
        {
            severity: {
                key: values[key]
                for key in ("events_per_incident", "downtime_hours", "response_hours")
            }
            for severity, values in assumptions.items()
        },
        multipliers,
        business_cost_per_hour,
        response_team_hourly_rate,
    )

    financial_assumptions = (
        pd.DataFrame.from_dict(assumptions, orient="index")
        .rename_axis("Severity Level")
        .reset_index()[
            ["Severity Level", "legal_compliance_cost", "notification_cost", "remediation_cost"]
        ]
    )
    detail = detail.merge(financial_assumptions, on="Severity Level", how="left")
    missing = detail[
        ["legal_compliance_cost", "notification_cost", "remediation_cost"]
    ].isna().any(axis=1)
    if missing.any():
        severities = detail.loc[missing, "Severity Level"].unique()
        raise ValueError(f"Missing financial assumptions for: {', '.join(severities)}")

    detail["Adjusted incidents"] = detail["Estimated incidents"] * detail["Attack multiplier"]
    detail["Legal/compliance cost"] = detail["Adjusted incidents"] * detail["legal_compliance_cost"]
    detail["Notification cost"] = detail["Adjusted incidents"] * detail["notification_cost"]
    detail["Remediation cost"] = detail["Adjusted incidents"] * detail["remediation_cost"]
    detail["Potential financial loss"] = (
        detail["Recovery cost"]
        + detail["Legal/compliance cost"]
        + detail["Notification cost"]
        + detail["Remediation cost"]
    )

    totals = {
        **operational_totals,
        "legal_compliance_cost": float(detail["Legal/compliance cost"].sum()),
        "notification_cost": float(detail["Notification cost"].sum()),
        "remediation_cost": float(detail["Remediation cost"].sum()),
        "potential_financial_loss": float(detail["Potential financial loss"].sum()),
    }
    return detail, totals


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate potential financial loss from cybersecurity log events."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, help="Optional CSV path for detailed estimates.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    detail, totals = estimate_financial_loss(load_data(args.csv))
    if args.output:
        detail.to_csv(args.output, index=False)
    print("Potential financial-loss estimate")
    print(f"Log events: {totals['log_events']:,.0f}")
    print(f"Estimated incidents: {totals['estimated_incidents']:,.1f}")
    print(f"Estimated downtime: {totals['downtime_hours']:,.1f} hours")
    print(f"Recovery cost (INR): INR {totals['recovery_cost']:,.0f}")
    print(f"Legal/compliance cost (INR): INR {totals['legal_compliance_cost']:,.0f}")
    print(f"Notification cost (INR): INR {totals['notification_cost']:,.0f}")
    print(f"Remediation cost (INR): INR {totals['remediation_cost']:,.0f}")
    print(f"Potential financial loss (INR): INR {totals['potential_financial_loss']:,.0f}")
    if args.output:
        print(f"Detailed estimates: {args.output}")


if __name__ == "__main__":
    main()
