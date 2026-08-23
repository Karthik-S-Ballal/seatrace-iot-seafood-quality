from __future__ import annotations
import pandas as pd


def validate_temperature(df: pd.DataFrame) -> pd.Series:
    return df["temperature"].between(-5, 20)


def validate_humidity(df: pd.DataFrame) -> pd.Series:
    return df["humidity"].between(0, 100)


def validate_timestamp(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["timestamp"], errors="coerce").notna()


def validate_gps(df: pd.DataFrame) -> pd.Series:
    return df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)


def detect_sensor_anomalies(df: pd.DataFrame, jump_threshold: float = 3.0) -> pd.Series:
    ordered = df.sort_values(["shipment_id", "timestamp"]).copy()
    delta = ordered.groupby("shipment_id")["temperature"].diff().abs()
    result = delta.gt(jump_threshold)
    result.index = ordered.index
    return result.reindex(df.index).fillna(False)


def generate_quality_report(df: pd.DataFrame) -> dict:
    report = {
        "records": int(len(df)),
        "shipments": int(df["shipment_id"].nunique()),
        "missing_temperature_pct": float(df["temperature"].isna().mean() * 100),
        "missing_humidity_pct": float(df["humidity"].isna().mean() * 100),
        "duplicate_records": int(df.duplicated(["shipment_id", "timestamp"]).sum()),
        "invalid_temperature": int((~validate_temperature(df)).sum()),
        "invalid_humidity": int((~validate_humidity(df)).sum()),
        "invalid_timestamp": int((~validate_timestamp(df)).sum()),
        "invalid_gps": int((~validate_gps(df)).sum()),
        "sensor_jump_anomalies": int(detect_sensor_anomalies(df).sum()),
    }
    return report
