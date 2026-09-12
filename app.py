"""Interactive Streamlit dashboard for cybersecurity attack data."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

from analysis_module import category_counts, dataset_summary, load_data
from ml_module import CATEGORICAL_FEATURES, NUMERIC_FEATURES, predict_attack


DATASET_PATH = Path(__file__).with_name("cybersecurity_attacks.csv")
MODEL_PATH = Path(__file__).with_name("attack_type_model.joblib")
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
    .stApp { background: #f4f6f8; color: #17313a; font-family: "Trebuchet MS", "Segoe UI", sans-serif; }
    .stApp h1, .stApp h2, .stApp h3 { color: #123a4a; letter-spacing: 0; }
    .stApp p, .stApp label, .stApp span, .stApp div { color: #17313a; }
    [data-testid="stSidebar"] { background: #15232e; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span { color: #f4fafb !important; }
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
    div[data-testid="stMetric"] { background: white; border: 1px solid #dce5e8; padding: 1rem; border-radius: 10px; }
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #17313a !important; }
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
    st.bar_chart(category_counts(filtered, "Attack Type").set_index("Attack Type"), y="count", color="#1f6970")
with chart_right:
    st.caption("Events by severity")
    st.bar_chart(category_counts(filtered, "Severity Level").set_index("Severity Level"), y="count", color="#d47742")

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
st.altair_chart(severity_chart, use_container_width=True)

st.subheader("Filtered records")
st.download_button(
    "Download filtered CSV",
    filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_cybersecurity_attacks.csv",
    mime="text/csv",
)
st.dataframe(filtered, use_container_width=True, height=440, hide_index=True)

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