from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.monitoring.risk import risk_band, operational_recommendation, threshold_alert

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

st.set_page_config(page_title="SeaTrace", page_icon="🐟", layout="wide")
st.title("🐟 SeaTrace")
st.caption("IoT-based seafood supply-chain quality monitoring — demonstration system")

sensor_path = DATA / "sensor_readings.csv"
shipment_path = DATA / "shipment_features.csv"
metrics_path = REPORTS / "model_comparison.csv"

if not sensor_path.exists() or not shipment_path.exists():
    st.warning("Run `python scripts/run_pipeline.py` before opening the dashboard.")
    st.stop()

sensor = pd.read_csv(sensor_path, parse_dates=["timestamp"])
shipment = pd.read_csv(shipment_path)
metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()

pages = ["Overview", "Live Monitoring", "Shipment Analysis", "Analytics", "Sustainability", "Model Insights"]
page = st.sidebar.radio("Page", pages)

st.sidebar.info(
    "All default sensor streams and quality targets are simulated. "
    "Risk thresholds are project-defined demonstration values."
)

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shipments", f"{shipment.shipment_id.nunique():,}")
    c2.metric("Avg temperature", f"{sensor.temperature.mean():.2f} °C")
    c3.metric("Excursion records", f"{int(sensor.temperature_excursion_flag.sum()):,}")
    c4.metric("High/Critical", f"{int((shipment.spoilage_risk >= 50).sum()):,}")

    fig = px.histogram(shipment, x="quality_score", nbins=30, title="Simulated shipment quality distribution")
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.scatter(
        shipment, x="mean_temperature", y="quality_score",
        color="quality_class", hover_data=["shipment_id", "species"],
        title="Quality vs mean temperature"
    )
    st.plotly_chart(fig2, use_container_width=True)

elif page == "Live Monitoring":
    sid = st.selectbox("Shipment", sorted(sensor.shipment_id.unique()))
    s = sensor[sensor.shipment_id == sid].copy()
    latest = s.iloc[-1]
    sh = shipment[shipment.shipment_id == sid].iloc[0]
    risk = float(sh.spoilage_risk)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temperature", f"{latest.temperature:.2f} °C")
    c2.metric("Humidity", f"{latest.humidity:.1f}%")
    c3.metric("Risk", f"{risk:.1f}%")
    c4.metric("Status", risk_band(risk))

    fig = px.line(s, x="timestamp", y="temperature", title=f"{sid} temperature timeline")
    fig.add_hline(y=5, line_dash="dash", annotation_text="Demonstration alert threshold")
    st.plotly_chart(fig, use_container_width=True)

    st.write(operational_recommendation(risk, float(latest.temperature)))

elif page == "Shipment Analysis":
    sid = st.selectbox("Shipment", sorted(shipment.shipment_id.unique()))
    sh = shipment[shipment.shipment_id == sid].iloc[0]
    s = sensor[sensor.shipment_id == sid]

    st.subheader(f"{sid} — {sh.species}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Quality", f"{sh.quality_score:.1f}/100")
    c2.metric("Spoilage risk", f"{sh.spoilage_risk:.1f}%")
    c3.metric("Transport", f"{sh.transport_duration_hours:.1f} h")
    c4.metric("Storage", f"{sh.storage_duration_hours:.1f} h")

    fig = px.line(s, x="timestamp", y=["temperature", "humidity"], title="Sensor timeline")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Main risk factors")
    factors = {
        "Temperature excursion count": sh.temperature_excursion_count,
        "Cumulative temperature exposure": sh.cumulative_temperature_exposure,
        "Mean temperature": sh.mean_temperature,
        "Storage duration": sh.storage_duration_hours,
        "Anomaly count": sh.anomaly_count,
    }
    st.dataframe(pd.DataFrame(factors.items(), columns=["Feature", "Value"]), use_container_width=True)

elif page == "Analytics":
    st.subheader("Temperature and logistics analytics")
    fig = px.scatter(
        shipment, x="total_supply_chain_hours", y="spoilage_risk",
        color="species", hover_data=["shipment_id"],
        title="Risk vs total supply-chain duration"
    )
    st.plotly_chart(fig, use_container_width=True)

    corr_cols = [
        "mean_temperature", "max_temperature", "temperature_std",
        "mean_humidity", "temperature_excursion_count",
        "cumulative_temperature_exposure", "storage_duration_hours",
        "transport_duration_hours", "spoilage_risk"
    ]
    corr = shipment[corr_cols].corr(numeric_only=True)
    fig2 = px.imshow(corr, text_auto=".2f", title="Shipment-level correlation matrix")
    st.plotly_chart(fig2, use_container_width=True)

elif page == "Sustainability":
    st.subheader("Operational scenario analysis")
    threshold_events = int(sensor.groupby("shipment_id")["temperature"].max().gt(5).sum())
    predictive_events = int((shipment.spoilage_risk >= 50).sum())
    no_monitoring = int((shipment.spoilage_risk >= 50).sum())

    scenario = pd.DataFrame({
        "Scenario": ["A: No monitoring", "B: Threshold monitoring", "C: Predictive monitoring"],
        "High-risk/intervention opportunities": [no_monitoring, threshold_events, predictive_events],
    })
    st.dataframe(scenario, hide_index=True, use_container_width=True)

    st.info(
        "These are event counts in the simulated environment. They are not estimates "
        "of real food waste, monetary savings, or carbon reduction."
    )

elif page == "Model Insights":
    st.subheader("Model comparison")
    if metrics.empty:
        st.info("No model report found.")
    else:
        st.dataframe(
            metrics.sort_values(["feature_set", "pr_auc"], ascending=[True, False]),
            hide_index=True, use_container_width=True
        )
        fig = px.bar(
            metrics, x="model", y="pr_auc", color="feature_set",
            barmode="group", title="PR-AUC by model and feature set"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "### Explainability\n"
        "The repository includes a SHAP helper for tree-based models. "
        "Use it in a notebook or add it to this page after selecting a specific fitted model."
    )
