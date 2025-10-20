# Healthcare Fraud Detection API (Render-ready)

FastAPI service that trains and serves a **soft-voting ensemble** (Logistic Regression + Random Forest) for claim-level fraud scoring from **JSON tabular features**.

## Endpoints
- `GET /` and `GET /health` → `{"status":"ok"}`
- `POST /train` → body:
```json
{
  "target": "label",
  "records": [
    {"claim_amount": 1200, "patient_age": 65, "num_procedures": 3, "provider_risk": 0.7, "label": 1},
    {"claim_amount": 200,  "patient_age": 45, "num_procedures": 1, "provider_risk": 0.1, "label": 0}
  ]
}
```
- `POST /predict` → body:
```json
{ "features": { "claim_amount": 950, "patient_age": 58, "num_procedures": 2, "provider_risk": 0.4 } }
```

## Deploy on Render
**Start command**
```
uvicorn app:app --host 0.0.0.0 --port $PORT
```
After deploy, call `/train` once with your JSON records, then use `/predict`.

## Notes
- Generic schema using `DictVectorizer` — works with your existing paper’s tabular features without exposing dataset details.