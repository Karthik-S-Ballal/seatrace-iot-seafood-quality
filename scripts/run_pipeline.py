from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sensors.simulator import simulate_supply_chain
from src.preprocessing.validation import generate_quality_report
from src.features.engineering import build_shipment_features, feature_sets
from src.models.train import train_experiments
from src.utils.io import save_json, save_csv


def main():
    parser = argparse.ArgumentParser(description="Run the SeaTrace end-to-end demo pipeline.")
    parser.add_argument("--shipments", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    processed = ROOT / "data" / "processed"
    reports = ROOT / "reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    sensor = simulate_supply_chain(shipments=args.shipments, seed=args.seed)
    quality = generate_quality_report(sensor)
    shipment = build_shipment_features(sensor)

    sensor.to_csv(processed / "sensor_readings.csv", index=False)
    shipment.to_csv(processed / "shipment_features.csv", index=False)
    save_json(quality, reports / "data_quality.json")

    metrics = train_experiments(shipment, feature_sets(), model_dir=str(ROOT / "models"))
    save_csv(metrics, reports / "model_comparison.csv")

    print("\nSeaTrace pipeline complete.")
    print(f"Sensor records: {len(sensor):,}")
    print(f"Shipments: {sensor['shipment_id'].nunique():,}")
    print("\nModel comparison:")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
