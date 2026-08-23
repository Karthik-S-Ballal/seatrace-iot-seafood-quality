from src.sensors.simulator import simulate_supply_chain


def test_simulator_is_reproducible():
    a = simulate_supply_chain(shipments=3, seed=42)
    b = simulate_supply_chain(shipments=3, seed=42)
    assert a.equals(b)


def test_simulator_has_required_columns():
    df = simulate_supply_chain(shipments=3, seed=42)
    required = {
        "shipment_id", "timestamp", "temperature", "humidity",
        "latitude", "longitude", "quality_score", "spoilage_risk"
    }
    assert required.issubset(df.columns)
