from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Route:
    name: str
    points: tuple[tuple[float, float], ...]


ROUTES = (
    Route("Galway-Dublin-NorthernIreland", ((53.2707, -9.0568), (53.3498, -6.2603), (54.5973, -5.9301))),
    Route("Galway-Cork-Dublin", ((53.2707, -9.0568), (51.8985, -8.4756), (53.3498, -6.2603))),
    Route("Dublin-Liverpool-Manchester", ((53.3498, -6.2603), (53.4084, -2.9916), (53.4808, -2.2426))),
)


def _interpolate_route(points, n):
    segments = []
    lengths = []
    for a, b in zip(points[:-1], points[1:]):
        length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        segments.append((a, b))
        lengths.append(length)
    total = sum(lengths)
    distances = np.linspace(0, total, n)
    out = []
    for d in distances:
        acc = 0.0
        for (a, b), length in zip(segments, lengths):
            if d <= acc + length or length == lengths[-1]:
                frac = 0 if length == 0 else (d - acc) / length
                out.append((a[0] + frac * (b[0] - a[0]), a[1] + frac * (b[1] - a[1])))
                break
            acc += length
    return out


def _quality_score(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Create a transparent demonstration-only shipment quality target."""
    g = df.groupby("shipment_id").agg(
        mean_temperature=("temperature", "mean"),
        max_temperature=("temperature", "max"),
        humidity=("humidity", "mean"),
        excursion_count=("temperature_excursion_flag", "sum"),
        total_supply_chain_hours=("total_supply_chain_hours", "first"),
    )
    exposure = np.maximum(g["mean_temperature"] - 3.0, 0) + 0.45 * np.maximum(g["max_temperature"] - 5.0, 0)
    temp_penalty = 9.0 * exposure
    duration_penalty = 0.18 * g["total_supply_chain_hours"]
    humidity_penalty = 0.04 * np.maximum(g["humidity"] - 85.0, 0)
    excursion_penalty = 3.8 * g["excursion_count"]
    noise = rng.normal(0, 2.0, len(g))
    scores = np.clip(
        100 - temp_penalty - duration_penalty - humidity_penalty - excursion_penalty + noise,
        0, 100
    )
    score_map = pd.Series(scores, index=g.index)
    return df["shipment_id"].map(score_map).to_numpy()


def simulate_supply_chain(
    shipments: int = 600,
    interval_minutes: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    product_types = ["fresh_fillet", "whole_fish", "shellfish"]
    species = ["salmon", "mackerel", "cod", "hake"]
    modes = ["refrigerated_truck", "truck_ferry_truck"]

    rows = []
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for i in range(shipments):
        shipment_id = f"ST-{i+1:05d}"
        route = ROUTES[i % len(ROUTES)]
        duration_hours = float(rng.uniform(10, 42))
        storage_hours = float(rng.uniform(2, 24))
        n = max(12, int((duration_hours * 60) / interval_minutes))
        start = base_time + timedelta(hours=float(i * 4))
        timestamps = [start + timedelta(minutes=interval_minutes * j) for j in range(n)]
        route_points = _interpolate_route(route.points, n)

        base_temp = rng.normal(2.5, 0.35)
        temp = base_temp + rng.normal(0, 0.18, n)
        # Door/opening and refrigeration events.
        event_count = int(rng.poisson(1.25))
        for _ in range(event_count):
            center = int(rng.integers(1, max(2, n - 2)))
            width = int(rng.integers(2, max(3, min(12, n // 3))))
            magnitude = float(rng.uniform(3.0, 6.5))
            end = min(n, center + width)
            temp[center:end] += magnitude * np.exp(-np.arange(end-center) / max(1, width / 2))
        temp = np.clip(temp, -1.5, 12.0)

        humidity = np.clip(84 + rng.normal(0, 3.5, n) + 0.7 * (temp - 3), 55, 99)
        excursion = (temp > 5.0).astype(int)

        for j, (ts, (lat, lon)) in enumerate(zip(timestamps, route_points)):
            rows.append({
                "shipment_id": shipment_id,
                "timestamp": ts,
                "product_type": rng.choice(product_types) if j == 0 else None,
                "species": rng.choice(species) if j == 0 else None,
                "transport_mode": rng.choice(modes) if j == 0 else None,
                "route": route.name,
                "departure_time": timestamps[0],
                "arrival_time": timestamps[-1],
                "transport_duration_hours": duration_hours,
                "storage_duration_hours": storage_hours,
                "temperature": float(temp[j]),
                "humidity": float(humidity[j]),
                "latitude": float(lat + rng.normal(0, 0.002)),
                "longitude": float(lon + rng.normal(0, 0.002)),
                "temperature_excursion_flag": int(excursion[j]),
            })

    df = pd.DataFrame(rows)
    first = df.groupby("shipment_id")[["product_type", "species", "transport_mode"]].first()
    for col in first:
        df[col] = df["shipment_id"].map(first[col])
    df["total_supply_chain_hours"] = df["transport_duration_hours"] + df["storage_duration_hours"]
    df["quality_score"] = _quality_score(df, rng)
    df["quality_class"] = pd.cut(
        df["quality_score"],
        bins=[-np.inf, 35, 60, 80, np.inf],
        labels=["Spoiled", "At Risk", "Acceptable", "Fresh"],
    ).astype(str)
    df["spoilage_risk"] = 100 - df["quality_score"]
    df["intervention_required"] = (df["spoilage_risk"] >= 50).astype(int)
    return df.sort_values(["shipment_id", "timestamp"]).reset_index(drop=True)
