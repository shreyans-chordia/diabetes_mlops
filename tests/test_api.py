import os

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(
    not os.path.exists("model"),
    reason="model/ folder not found - run `python src/train.py` first",
)

HIGH_RISK = {
    "Pregnancies": 6, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 35,
    "Insulin": 0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50,
}
LOW_RISK = {
    "Pregnancies": 1, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 29,
    "Insulin": 0, "BMI": 26.6, "DiabetesPedigreeFunction": 0.351, "Age": 31,
}


@pytest.fixture(scope="module")
def client():
    from src.app import app  # imported here so the skip above applies first

    # "with" runs the app's startup (lifespan), which loads the model
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_returns_valid_response(client):
    response = client.post("/predict", json=HIGH_RISK)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"prediction", "probability", "threshold", "status"}
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["status"] == ("diabetic" if body["prediction"] == 1 else "healthy")


def test_high_risk_scores_higher_than_low_risk(client):
    high = client.post("/predict", json=HIGH_RISK).json()["probability"]
    low = client.post("/predict", json=LOW_RISK).json()["probability"]
    assert high > low


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in HIGH_RISK.items() if k != "Glucose"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_rejects_non_numeric_value(client):
    bad = {**HIGH_RISK, "Age": "fifty"}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


@pytest.mark.parametrize("field, value", [
    ("Age", 500), ("Age", 0), ("Glucose", -5), ("BMI", 120), ("BloodPressure", 250),
])
def test_predict_rejects_out_of_range_values(client, field, value):
    response = client.post("/predict", json={**HIGH_RISK, field: value})
    assert response.status_code == 422


def test_predict_rejects_unknown_field(client):
    response = client.post("/predict", json={**HIGH_RISK, "Weight": 80})
    assert response.status_code == 422


def test_predict_accepts_zero_for_unmeasured_values(client):
    response = client.post("/predict", json={**HIGH_RISK, "Insulin": 0, "SkinThickness": 0})
    assert response.status_code == 200


def test_prediction_uses_the_serving_threshold(client):
    from src.app import load_serving_config

    expected = float(load_serving_config().get("threshold", 0.5))
    assert client.app.state.threshold == expected
    for patient in (HIGH_RISK, LOW_RISK):
        body = client.post("/predict", json=patient).json()
        assert body["threshold"] == expected
        assert body["prediction"] == int(body["probability"] >= expected)


def test_model_info_matches_serving_config(client):
    from src.app import load_serving_config

    cfg = load_serving_config()
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == float(cfg.get("threshold", 0.5))
    assert body["estimator"]
    for key in ("model", "registered_version"):
        if key in cfg:
            assert body[key] == cfg[key]
