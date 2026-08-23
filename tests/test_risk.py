from src.monitoring.risk import risk_band, threshold_alert


def test_risk_bands():
    assert risk_band(10) == "LOW"
    assert risk_band(30) == "MODERATE"
    assert risk_band(60) == "HIGH"
    assert risk_band(90) == "CRITICAL"


def test_threshold_alert():
    assert threshold_alert(6.0)
    assert not threshold_alert(4.0)
