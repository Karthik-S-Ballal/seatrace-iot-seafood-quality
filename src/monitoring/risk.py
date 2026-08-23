from __future__ import annotations


def risk_band(score: float) -> str:
    if score < 25:
        return "LOW"
    if score < 50:
        return "MODERATE"
    if score < 75:
        return "HIGH"
    return "CRITICAL"


def operational_recommendation(risk: float, temperature: float) -> str:
    if risk >= 75:
        return "Inspect shipment, verify refrigeration, and review remaining transport time."
    if risk >= 50 or temperature > 5:
        return "Verify refrigeration and monitor the shipment closely."
    if risk >= 25:
        return "Continue monitoring and review upcoming handling/storage steps."
    return "No immediate intervention indicated by the demonstration rules."


def threshold_alert(temperature: float, threshold: float = 5.0) -> bool:
    return temperature > threshold
