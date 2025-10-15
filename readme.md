# Install env

```bash
conda create -n used_cars python=3.13.5 -y
conda activate used_cars
pip install -r requirements.txt
```

# Train

```bash
python preprosecing_data.py 
python train_models.py # if necessary
python train_best_model.py 
```

### Set up: 

  ```bash
  export STRICT_VALIDATION=false
  ```

### Run the API

From your project root (where `app/` lives):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

* Test API check: `GET http://localhost:8000/test` → `{"status":"ok"}`

### Calling the `/predict` endpoint

#### cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

#### Python (requests)

```python
import requests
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
r = requests.post("http://localhost:8000/predict", json=payload)
print(r.json())
```

### 6) Expected response

```json
{
  "price": 0,
  "warnings": []
}
```

If inputs are outside training percentiles or categories are unseen (and `STRICT_VALIDATION=false`), warnings will be populated.


