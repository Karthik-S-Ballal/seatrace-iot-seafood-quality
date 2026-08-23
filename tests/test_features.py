from src.sensors.simulator import simulate_supply_chain
from src.features.engineering import build_shipment_features


def test_feature_engineering_creates_one_row_per_shipment():
    sensor = simulate_supply_chain(shipments=8, seed=1)
    features = build_shipment_features(sensor)
    assert len(features) == 8
    assert features.shipment_id.nunique() == 8
    assert "cumulative_temperature_exposure" in features.columns
