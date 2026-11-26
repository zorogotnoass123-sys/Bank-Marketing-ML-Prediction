
from fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():
    customer = {
        "age": 35,
        "balance": 1500,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "housing": "yes",
        "loan": "no",
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["yes", "no"]
    assert 0 <= result["subscription_probability"] <= 1
    assert result["model"] == "Random Forest"
    assert result["model_version"] == "1.0.0"


def test_prediction_rejects_invalid_input():
    customer = {
        "age": -5,
        "balance": 1500,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "housing": "yes",
        "loan": "no",
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
