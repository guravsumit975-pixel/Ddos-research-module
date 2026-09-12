"""Interactive Streamlit dashboard for cybersecurity attack data."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

from analysis_module import (
    category_counts,
    dataset_summary,
    estimate_operational_impact,
    load_data,
)
from ml_module import CATEGORICAL_FEATURES, NUMERIC_FEATURES, predict_attack


DATASET_PATH = Path(__file__).with_name("cybersecurity_attacks.csv")
MODEL_PATH = Path(__file__).with_name("attack_type_model.joblib")
DEFAULT_SEVERITY_ASSUMPTIONS = {
    "High": {"events_per_incident": 25.0, "downtime_hours": 8.0, "response_hours": 12.0},
    "Medium": {"events_per_incident": 50.0, "downtime_hours": 4.0, "response_hours": 6.0},
    "Low": {"events_per_incident": 100.0, "downtime_hours": 1.0, "response_hours": 2.0},
}
DEFAULT_ATTACK_MULTIPLIERS = {"DDoS": 1.2, "Intrusion": 1.1, "Malware": 1.0}
REQUIRED_COLUMNS = {
    "Attack Type",
    "Severity Level",
    "Protocol",
    "Anomaly Scores",
    "Source IP Address",
    "Destination IP Address",
}

st.set_page_config(page_title="Cybersecurity Attack Monitor", page_icon="🛡", layout="wide")

st.markdown(
    """
    <style>
    .stApp p, .stApp label, .stApp span, .stApp div { color: #17313a; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] input { color: #17313a !important; background: #ffffff !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] * { color: #17313a !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div { background: #ffffff; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section { background: #213743; border-color: #7caab0; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] small { color: #d8ebed !important; }
    [data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] { background: #f0a36d; }
    [data-testid="stDownloadButton"] button, [data-testid="stButton"] button { color: #ffffff; background: #1f6970; border: 0; font-weight: 600; }
    [data-testid="stDownloadButton"] button:hover, [data-testid="stButton"] button:hover { color: #ffffff; background: #155158; }
    [data-testid="stDataFrame"] { border: 1px solid #d5e0e3; }
    .hero { background: linear-gradient(120deg, #123a4a, #1f6970); color: white; padding: 2rem 2.25rem; border-radius: 0 0 14px 14px; margin: -1rem -1rem 1.5rem; }
    .hero h1 { margin: 0; color: #ffffff; font-family: Georgia, serif; font-size: 2.25rem; }
    .hero p { margin: .5rem 0 0; color: #e2f2f2 !important; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #dce5e8; padding: 1rem; border-radius: 10px; min-width: 0; }
    div[data-testid="stMetric"] label { color: #17313a !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #17313a !important;
        font-size: 1.55rem !important;
        line-height: 1.15;
        white-space: nowrap;
        overflow: visible;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_data(source: str | bytes) -> pd.DataFrame:
    if isinstance(source, bytes):
        return load_data(BytesIO(source))
    return load_data(source)


@st.cache_resource(show_spinner=False)
def get_model(path: str):
    import joblib

    return joblib.load(path)


def options(data: pd.DataFrame, column: str) -> list[str]:
    return sorted(data[column].dropna().astype(str).unique().tolist())


def compact_number(value: float, prefix: str = "", suffix: str = "") -> str:
    """Format large values with familiar k/M/B/T/Q abbreviations."""
    absolute_value = abs(value)
    units = [
        (1_000_000_000_000_000, "Q"),
        (1_000_000_000_000, "T"),
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "k"),
    ]
    for divisor, unit in units:
        if absolute_value >= divisor:
            compact = value / divisor
            decimals = 2 if absolute_value / divisor < 10 else 1
            return f"{prefix}{compact:,.{decimals}f}{unit}{suffix}"
    return f"{prefix}{value:,.1f}{suffix}"


def validate_data(data: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        st.error(f"This CSV is missing required columns: {missing_list}")
        st.stop()


st.markdown(
    '<div class="hero"><h1>Cybersecurity Attack Monitor</h1><p>Investigate network events, isolate suspicious patterns, and estimate attack type.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Data source")
    upload = st.file_uploader("Upload a compatible CSV", type="csv")
    source = upload.getvalue() if upload else str(DATASET_PATH)
    data = get_data(source)
    validate_data(data)
    st.caption(f"{len(data):,} records loaded")

    st.header("Filters")
    selected_attack = st.selectbox("Attack type", ["All", *options(data, "Attack Type")])
    selected_severity = st.selectbox("Severity", ["All", *options(data, "Severity Level")])
    selected_protocol = st.selectbox("Protocol", ["All", *options(data, "Protocol")])
    selected_action = st.selectbox("Action taken", ["All", *options(data, "Action Taken")])
    selected_segment = st.selectbox("Network segment", ["All", *options(data, "Network Segment")])

    anomaly_min = float(data["Anomaly Scores"].min())
    anomaly_max = float(data["Anomaly Scores"].max())
    anomaly_range = st.slider("Anomaly score", anomaly_min, anomaly_max, (anomaly_min, anomaly_max))
    search_ip = st.text_input("Search source or destination IP")

filtered = data.copy()
if selected_attack != "All":
    filtered = filtered[filtered["Attack Type"] == selected_attack]
if selected_severity != "All":
    filtered = filtered[filtered["Severity Level"] == selected_severity]
if selected_protocol != "All":
    filtered = filtered[filtered["Protocol"] == selected_protocol]
if selected_action != "All":
    filtered = filtered[filtered["Action Taken"] == selected_action]
if selected_segment != "All":
    filtered = filtered[filtered["Network Segment"] == selected_segment]
filtered = filtered[filtered["Anomaly Scores"].between(*anomaly_range)]
if search_ip:
    source_mask = filtered["Source IP Address"].astype(str).str.contains(search_ip, case=False, na=False)
    destination_mask = filtered["Destination IP Address"].astype(str).str.contains(search_ip, case=False, na=False)
    filtered = filtered[source_mask | destination_mask]

summary = dataset_summary(filtered)
metric_columns = st.columns(4)
metric_columns[0].metric("Matching events", f"{summary['rows']:,}")
metric_columns[1].metric("Attack types", len(summary["attack_types"]))
metric_columns[2].metric("Missing values", f"{summary['missing_values']:,}")
metric_columns[3].metric("Duplicate rows", f"{summary['duplicate_rows']:,}")

st.subheader("Threat overview")
chart_left, chart_right = st.columns(2)
with chart_left:
    st.caption("Events by attack type")
    st.bar_chart(
        category_counts(filtered, "Attack Type").set_index("Attack Type"),
        y="count",
        color="#1f6970",
        width="stretch",
    )
with chart_right:
    st.caption("Events by severity")
    st.bar_chart(
        category_counts(filtered, "Severity Level").set_index("Severity Level"),
        y="count",
        color="#d47742",
        width="stretch",
    )

combined_counts = (
    filtered.groupby(["Attack Type", "Severity Level"], observed=True)
    .size()
    .reset_index(name="Events")
)
st.caption("Attack type and severity distribution")
severity_chart = alt.Chart(combined_counts).mark_bar().encode(
    x=alt.X("Events:Q", title="Events"),
    y=alt.Y("Severity Level:N", title="Severity", sort=["Low", "Medium", "High"]),
    yOffset=alt.YOffset("Attack Type:N", title="Attack type"),
    color=alt.Color("Attack Type:N", title="Attack type"),
    tooltip=["Attack Type", "Severity Level", "Events"],
).properties(height=240)
st.altair_chart(severity_chart, width="stretch")

st.divider()
st.subheader("Estimated operational impact")
st.warning(
    "This is a planning estimate, not a count of confirmed incidents. "
    "Raw log events are converted to expected incidents using the assumptions below."
)

with st.expander("Review or edit estimation assumptions"):
    st.caption(
        "Starting values are illustrative. Replace them with rates from your incident history, "
        "finance team, and response-team staffing model."
    )
    rate_columns = st.columns(2)
    business_cost_per_hour = rate_columns[0].number_input(
        "Business cost per downtime hour (INR)",
        min_value=0.0,
        value=830000.0,
        step=5000.0,
    )
    response_team_hourly_rate = rate_columns[1].number_input(
        "Incident-response team rate (INR/hour)",
        min_value=0.0,
        value=14525.0,
        step=500.0,
    )

    st.markdown("**Severity assumptions**")
    st.caption("Expected incidents = log events / events per incident")
    severity_levels = [
        "High",
        "Medium",
        "Low",
        *[
            severity
            for severity in options(data, "Severity Level")
            if severity not in {"High", "Medium", "Low"}
        ],
    ]
    severity_assumptions: dict[str, dict[str, float]] = {}
    for severity in severity_levels:
        defaults = DEFAULT_SEVERITY_ASSUMPTIONS.get(
            severity, DEFAULT_SEVERITY_ASSUMPTIONS["Medium"]
        )
        assumption_columns = st.columns(3)
        events_per_incident = assumption_columns[0].number_input(
            f"{severity}: events/incident",
            min_value=1.0,
            value=defaults["events_per_incident"],
            step=1.0,
            key=f"events_per_incident_{severity}",
        )
        downtime_hours = assumption_columns[1].number_input(
            f"{severity}: downtime hours",
            min_value=0.0,
            value=defaults["downtime_hours"],
            step=0.5,
            key=f"downtime_hours_{severity}",
        )
        response_hours = assumption_columns[2].number_input(
            f"{severity}: response hours",
            min_value=0.0,
            value=defaults["response_hours"],
            step=0.5,
            key=f"response_hours_{severity}",
        )
        severity_assumptions[severity] = {
            "events_per_incident": events_per_incident,
            "downtime_hours": downtime_hours,
            "response_hours": response_hours,
        }

    st.markdown("**Attack-type complexity multipliers**")
    st.caption("A multiplier above 1.0 increases both downtime and response effort.")
    attack_multipliers: dict[str, float] = {}
    multiplier_columns = st.columns(max(1, min(3, len(options(data, "Attack Type")))))
    for index, attack_type in enumerate(options(data, "Attack Type")):
        attack_multipliers[attack_type] = multiplier_columns[index % len(multiplier_columns)].number_input(
            f"{attack_type} multiplier",
            min_value=0.1,
            value=DEFAULT_ATTACK_MULTIPLIERS.get(attack_type, 1.0),
            step=0.1,
            key=f"attack_multiplier_{attack_type}",
        )

impact_detail, impact_totals = estimate_operational_impact(
    filtered,
    severity_assumptions,
    attack_multipliers,
    business_cost_per_hour,
    response_team_hourly_rate,
)
impact_metrics = st.columns(4)
impact_metrics[0].metric(
    "Estimated incidents",
    compact_number(impact_totals["estimated_incidents"]),
    help=f"Exact value: {impact_totals['estimated_incidents']:,.1f}",
)
impact_metrics[1].metric(
    "Estimated downtime",
    compact_number(impact_totals["downtime_hours"], suffix=" hours"),
    help=f"Exact value: {impact_totals['downtime_hours']:,.1f} hours",
)
impact_metrics[2].metric(
    "Response effort",
    compact_number(impact_totals["incident_response_hours"], suffix=" hours"),
    help=f"Exact value: {impact_totals['incident_response_hours']:,.1f} hours",
)
impact_metrics[3].metric(
    "Estimated recovery cost",
    compact_number(impact_totals["recovery_cost"], prefix="INR "),
    help=f"Exact value: INR {impact_totals['recovery_cost']:,.0f}",
)
st.caption(
    f"Exact values: {impact_totals['estimated_incidents']:,.1f} incidents | "
    f"{impact_totals['downtime_hours']:,.1f} downtime hours | "
    f"{impact_totals['incident_response_hours']:,.1f} response hours | "
    f"INR {impact_totals['recovery_cost']:,.0f} recovery cost. "
    "Recovery cost = downtime hours x business cost per hour + incident-response hours x team hourly rate."
)
impact_display = impact_detail[
    [
        "Attack Type",
        "Severity Level",
        "Log events",
        "Estimated incidents",
        "Downtime hours",
        "Incident-response hours",
        "Recovery cost",
    ]
].copy()
impact_display["Log events"] = impact_display["Log events"].map(
    lambda value: compact_number(float(value))
)
impact_display["Estimated incidents"] = impact_display["Estimated incidents"].map(
    lambda value: compact_number(float(value))
)
impact_display["Downtime hours"] = impact_display["Downtime hours"].map(
    lambda value: compact_number(float(value), suffix=" hours")
)
impact_display["Incident-response hours"] = impact_display["Incident-response hours"].map(
    lambda value: compact_number(float(value), suffix=" hours")
)
impact_display["Recovery cost"] = impact_display["Recovery cost"].map(
    lambda value: compact_number(float(value), prefix="INR ")
)
st.dataframe(
    impact_display,
    column_config={
        "Log events": st.column_config.TextColumn("Log events"),
        "Estimated incidents": st.column_config.TextColumn("Estimated incidents"),
        "Downtime hours": st.column_config.TextColumn("Downtime hours"),
        "Incident-response hours": st.column_config.TextColumn("Incident-response hours"),
        "Recovery cost": st.column_config.TextColumn("Recovery cost"),
    },
    hide_index=True,
)
st.caption("Table values use compact notation; exact values remain in the downloaded data and chart tooltips.")
st.caption("Estimated recovery cost by attack type and severity")
impact_chart = (
    alt.Chart(impact_detail)
    .mark_bar()
    .encode(
        x=alt.X("Attack Type:N", title="Attack type"),
        y=alt.Y("Recovery cost:Q", title="Recovery cost (INR)", axis=alt.Axis(format=",.0f")),
        xOffset=alt.XOffset("Severity Level:N", title="Severity"),
        color=alt.Color(
            "Severity Level:N",
            title="Severity",
            sort=["Low", "Medium", "High"],
            scale=alt.Scale(range=["#7caab0", "#d9a441", "#c95c54"]),
        ),
        tooltip=[
            "Attack Type",
            "Severity Level",
            alt.Tooltip("Log events:Q", format=",.0f"),
            alt.Tooltip("Estimated incidents:Q", format=",.1f"),
            alt.Tooltip("Downtime hours:Q", format=",.1f"),
            alt.Tooltip("Recovery cost:Q", format=",.0f"),
        ],
    )
    .properties(height=320)
)
st.altair_chart(impact_chart, width="stretch")

st.subheader("Filtered records")
st.download_button(
    "Download filtered CSV",
    filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_cybersecurity_attacks.csv",
    mime="text/csv",
)
st.dataframe(filtered, width="stretch", height=440, hide_index=True)

st.divider()
st.subheader("Attack type prediction")
if MODEL_PATH.exists():
    model = get_model(str(MODEL_PATH))
    with st.expander("Classify a network event", expanded=False):
        input_columns = st.columns(3)
        record: dict[str, object] = {}
        for index, column in enumerate(NUMERIC_FEATURES):
            record[column] = input_columns[index % 3].number_input(column, value=float(data[column].median()))
        for index, column in enumerate(CATEGORICAL_FEATURES):
            values = options(data, column)
            record[column] = input_columns[index % 3].selectbox(column, values or ["Unknown"])
        if st.button("Predict attack type", type="primary"):
            result = predict_attack(model, record)
            st.success(f"Predicted attack type: {result['attack_type']}")
            probability_data = pd.DataFrame(
                {"Attack type": list(result["probabilities"]), "Probability": list(result["probabilities"].values())}
            ).set_index("Attack type")
            st.bar_chart(probability_data, y="Probability", color="#d47742")
else:
    st.info("Train the model with `python ml_module.py` to enable predictions.")