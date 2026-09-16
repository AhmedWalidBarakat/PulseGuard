"""
PulseGuard - predictive maintenance dashboard.
Predicts Remaining Useful Life (RUL) for a fleet of machines from rolling
sensor features, using a model trained on synthetic run-to-failure data.
"""

import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train import DATA_PATH, MODEL_PATH, METRICS_PATH, engineer_features, feature_columns

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');

:root {
    --pg-accent: #f59e0b;
    --pg-accent-soft: rgba(245, 158, 11, 0.14);
}

h1, h2, h3, [data-testid="stSidebar"] h2 {
    font-family: 'Space Grotesk', sans-serif !important;
}

.pg-hero {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.1rem;
}
.pg-hero .pg-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--pg-accent), #dc2626);
    font-size: 1.3rem;
}
.pg-hero h1 {
    margin: 0 !important;
    font-size: 1.9rem !important;
    letter-spacing: -0.02em;
}
.pg-tagline {
    color: var(--pg-accent);
    font-weight: 600;
    font-size: 0.95rem;
    margin: 0.2rem 0 1.1rem 0;
}

.pg-stat {
    background: var(--pg-accent-soft);
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.55rem;
}
.pg-stat .pg-stat-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.65;
}
.pg-stat .pg-stat-value {
    font-size: 0.95rem;
    font-weight: 600;
}
</style>
"""

HEALTHY_THRESHOLD = 60
MONITOR_THRESHOLD = 25


@st.cache_resource
def load_everything():
    if not os.path.exists(DATA_PATH) or not os.path.exists(MODEL_PATH):
        st.error("Missing data or model. Run `python simulate.py` then `python train.py` first.")
        st.stop()

    data = engineer_features(pd.read_csv(DATA_PATH))
    bundle = joblib.load(MODEL_PATH)
    model, features = bundle["model"], bundle["features"]
    data["predicted_RUL"] = model.predict(data[features])

    metrics = {}
    if os.path.exists(METRICS_PATH):
        import json

        with open(METRICS_PATH) as f:
            metrics = json.load(f)

    return data, metrics


def fleet_snapshot(data: pd.DataFrame) -> pd.DataFrame:
    """A realistic 'right now' reading per unit — most machines are still
    mid-life, not sampled at the very end of their run-to-failure history."""
    rng = np.random.default_rng(7)
    rows = []
    for unit_id, group in data.groupby("unit_id"):
        max_cycle = group["cycle"].max()
        frac = rng.uniform(0.4, 0.95)
        snapshot_cycle = max(1, int(max_cycle * frac))
        idx = (group["cycle"] - snapshot_cycle).abs().idxmin()
        rows.append(group.loc[idx])
    return pd.DataFrame(rows).sort_values("unit_id")


def status_for(rul: float) -> str:
    if rul >= HEALTHY_THRESHOLD:
        return "🟢 Healthy"
    if rul >= MONITOR_THRESHOLD:
        return "🟡 Monitor"
    return "🔴 Service soon"


st.set_page_config(page_title="PulseGuard", page_icon="⚙️", layout="centered")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

data, metrics = load_everything()
latest = fleet_snapshot(data)

with st.sidebar:
    st.markdown("## ⚙️ PulseGuard")
    st.caption("Predictive maintenance — remaining useful life forecasting")

    st.markdown(
        f"""<div class="pg-stat">
        <div class="pg-stat-label">Units monitored</div>
        <div class="pg-stat-value">{data['unit_id'].nunique()}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""<div class="pg-stat">
        <div class="pg-stat-label">Sensor readings</div>
        <div class="pg-stat-value">{len(data):,}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    if metrics:
        st.markdown(
            f"""<div class="pg-stat">
            <div class="pg-stat-label">Model RMSE (held-out units)</div>
            <div class="pg-stat-value">{metrics['rmse']:.1f} cycles</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""<div class="pg-stat">
            <div class="pg-stat-label">Model MAE (held-out units)</div>
            <div class="pg-stat-value">{metrics['mae']:.1f} cycles</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.divider()
    unit_id = st.selectbox("Inspect unit", sorted(data["unit_id"].unique()))

st.markdown(
    """<div class="pg-hero"><div class="pg-badge">⚙️</div><h1>PulseGuard</h1></div>
    <div class="pg-tagline">Forecasting equipment failure before it happens.</div>""",
    unsafe_allow_html=True,
)

st.subheader("Fleet status")
fleet_view = latest[["unit_id", "cycle", "predicted_RUL"]].copy()
fleet_view["status"] = fleet_view["predicted_RUL"].apply(status_for)
fleet_view.columns = ["Unit", "Latest cycle", "Predicted RUL", "Status"]
fleet_view["Predicted RUL"] = fleet_view["Predicted RUL"].round(1)
st.dataframe(fleet_view, hide_index=True, use_container_width=True)

st.subheader(f"Unit {unit_id} — sensor trends")
unit_data = data[data["unit_id"] == unit_id].sort_values("cycle")
st.line_chart(unit_data.set_index("cycle")[["temperature", "vibration", "pressure"]])

st.subheader(f"Unit {unit_id} — predicted vs. actual remaining useful life")
st.line_chart(unit_data.set_index("cycle")[["RUL", "predicted_RUL"]])

snapshot_row = latest[latest["unit_id"] == unit_id].iloc[0]
st.metric(
    f"Predicted RUL as of cycle {int(snapshot_row['cycle'])}",
    f"{snapshot_row['predicted_RUL']:.0f} cycles",
    delta=status_for(snapshot_row["predicted_RUL"]),
)
