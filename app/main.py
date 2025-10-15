import json, os
import pandas as pd
from fastapi import FastAPI, HTTPException
from joblib import load
from app.schemas import PredictRequest, PredictResponse

STRICT = os.environ.get('STRICT_VALIDATION', 'true').lower() == 'true'
print(f"STRICT_VALIDATION={STRICT}")

app = FastAPI(title="Predict Used Cars Price")
model = load("models/used_cars_catboost_best.joblib")

with open("models/metadata.json", "r") as f:
    META = json.load(f)

ALLOWED_MODEL = set(META["categories"]["model"])
ALLOWED_BRAND = set(META["categories"]["brand"])
ALLOWED_FUELTYPE = set(META["categories"]["fuelType"])
ALLOWED_VEHICLETYPE = set(META["categories"]["vehicleType"])
BOUNDS = META["bounds"]

@app.get("/test")
def test():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    warnings = []

    # categorical checks
    def check_categorical_column(name, val, allowed_list):
        if val is not None and val not in allowed_list:
            msg = f"{name} '{val}' not recognized; allowed={sorted(allowed_list)}"
            if STRICT:
                raise HTTPException(status_code=422, detail=msg)
            warnings.append(msg)

    check_categorical_column("Model", req.model, ALLOWED_MODEL)
    check_categorical_column("Brand", req.brand, ALLOWED_BRAND)
    check_categorical_column("FuelType", req.fuelType, ALLOWED_FUELTYPE)
    check_categorical_column("VehicleType", req.vehicleType, ALLOWED_VEHICLETYPE)

    # numeric OOD warnings
    def check_bounds(name, val):
        if val is None:
            return
        
        lo, hi = BOUNDS[name]["p01"], BOUNDS[name]["p99"]
        if val < lo or val > hi:
            msg = f"{name}={val} outside training [p01={lo:.2f}, p99={hi:.2f}]"
            if STRICT:
                raise HTTPException(status_code=422, detail=msg)
            warnings.append(msg)

    check_bounds("age", req.age)
    check_bounds("powerPS", req.powerPS)
    check_bounds("kilometer", req.kilometer)

    X_df = pd.DataFrame([{
        "abtest": req.abtest,
        "gearbox": req.gearbox,
        "notRepairedDamage": req.notRepairedDamage,
        "age": req.age,
        "powerPS": req.powerPS,
        "kilometer": req.kilometer,
        "monthOfRegistration": req.monthOfRegistration,
        "vehicleType": req.vehicleType,
        "model": req.model,
        "fuelType": req.fuelType,
        "brand": req.brand,
    }])
    
    print("Input DataFrame:")
    print(X_df)

    try:
        car_price = int(model.predict(X_df)[0])
    except Exception as e:
        # Surface a readable error instead of a 500 with no details
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return {"price": car_price, "warnings": warnings}