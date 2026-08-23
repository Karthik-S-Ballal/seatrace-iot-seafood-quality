from __future__ import annotations
import numpy as np
import pandas as pd


def build_shipment_features(sensor_df: pd.DataFrame) -> pd.DataFrame:
    df = sensor_df.sort_values(["shipment_id", "timestamp"]).copy()
    grouped = df.groupby("shipment_id", sort=False)

    out = grouped.agg(
        product_type=("product_type", "first"),
        species=("species", "first"),
        transport_mode=("transport_mode", "first"),
        route=("route", "first"),
        transport_duration_hours=("transport_duration_hours", "first"),
        storage_duration_hours=("storage_duration_hours", "first"),
        mean_temperature=("temperature", "mean"),
        max_temperature=("temperature", "max"),
        min_temperature=("temperature", "min"),
        temperature_std=("temperature", "std"),
        mean_humidity=("humidity", "mean"),
        max_humidity=("humidity", "max"),
        humidity_std=("humidity", "std"),
        temperature_excursion_count=("temperature_excursion_flag", "sum"),
        distance_lat=("latitude", lambda x: float(x.max() - x.min())),
        distance_lon=("longitude", lambda x: float(x.max() - x.min())),
        quality_score=("quality_score", "last"),
        quality_class=("quality_class", "last"),
        spoilage_risk=("spoilage_risk", "last"),
        intervention_required=("intervention_required", "last"),
    ).reset_index()

    df["above_4"] = np.maximum(df["temperature"] - 4.0, 0)
    exposure = grouped["above_4"].sum().rename("cumulative_temperature_exposure")
    time_above = grouped["above_4"].apply(lambda x: int((x > 0).sum())).rename("time_above_threshold")
    anomaly_count = df.groupby("shipment_id")["temperature"].apply(
        lambda x: int(x.diff().abs().gt(3).sum())
    ).rename("anomaly_count")

    out = out.merge(exposure, on="shipment_id")
    out = out.merge(time_above, on="shipment_id")
    out = out.merge(anomaly_count, on="shipment_id")

    out["total_supply_chain_hours"] = (
        out["transport_duration_hours"] + out["storage_duration_hours"]
    )
    out["temperature_x_duration"] = (
        out["mean_temperature"] * out["total_supply_chain_hours"]
    )
    out["humidity_x_temperature"] = out["mean_humidity"] * out["mean_temperature"]
    out["storage_x_temperature"] = out["storage_duration_hours"] * out["mean_temperature"]
    return out


def feature_sets() -> dict[str, list[str]]:
    return {
        "A_logistics": [
            "transport_duration_hours", "storage_duration_hours",
            "product_type", "species", "transport_mode", "route",
        ],
        "B_environment": [
            "transport_duration_hours", "storage_duration_hours",
            "product_type", "species", "transport_mode", "route",
            "mean_temperature", "max_temperature", "temperature_std",
            "mean_humidity", "max_humidity", "humidity_std",
        ],
        "C_full_sensor": [
            "transport_duration_hours", "storage_duration_hours",
            "product_type", "species", "transport_mode", "route",
            "mean_temperature", "max_temperature", "min_temperature",
            "temperature_std", "mean_humidity", "max_humidity", "humidity_std",
            "temperature_excursion_count", "cumulative_temperature_exposure",
            "time_above_threshold", "anomaly_count", "temperature_x_duration",
            "humidity_x_temperature", "storage_x_temperature",
        ],
    }
