import pandas as pd
from src.preprocessing.validation import validate_temperature, validate_humidity, validate_gps


def test_temperature_validation():
    df = pd.DataFrame({"temperature": [2.0, 5.0, 30.0]})
    assert validate_temperature(df).tolist() == [True, True, False]


def test_humidity_validation():
    df = pd.DataFrame({"humidity": [0, 50, 101]})
    assert validate_humidity(df).tolist() == [True, True, False]


def test_gps_validation():
    df = pd.DataFrame({"latitude": [53.2, 95], "longitude": [-6.2, 0]})
    assert validate_gps(df).tolist() == [True, False]
