import os

# Keep strict mode ON for these tests to expect 422 on bad inputs
os.environ.setdefault("STRICT_VALIDATION", "true")

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/test")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

def test_predict_ok():
    payload = {
        "abtest": "control",
        "vehicleType": "coupe",
        "gearbox": "automatik",
        "powerPS": 211,
        "model": "a5",
        "brand": "audi",
        "fuelType": "benzin",
        "notRepairedDamage": "nein",
        "age": 15,
        "kilometer": 60000,
        "monthOfRegistration": 4
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "price" in body
    assert isinstance(body["price"], int)
    assert "warnings" in body

def test_predict_bad_age():
    # Age out of schema bounds -> 422 in strict mode
    payload = {
        "abtest": "control",
        "vehicleType": "coupe",
        "gearbox": "automatik",
        "powerPS": 211,
        "model": "a5",
        "brand": "audi",
        "fuelType": "benzin",
        "notRepairedDamage": "nein",
        "age": 0,
        "kilometer": 60000,
        "monthOfRegistration": 4
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 422

def test_predict_abtest_strict():
    # Unknown category -> 422 in strict mode
    payload = {
        "abtest": "test123",
        "vehicleType": "coupe",
        "gearbox": "automatik",
        "powerPS": 211,
        "model": "a5",
        "brand": "audi",
        "fuelType": "benzin",
        "notRepairedDamage": "nein",
        "age": 0,
        "kilometer": 60000,
        "monthOfRegistration": 4
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 422