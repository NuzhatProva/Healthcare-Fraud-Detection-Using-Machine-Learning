# Healthcare Fraud Detection API 
An advanced fraud detection framework designed to identify anomalous healthcare claim patterns using multi-layer ensemble learning and explainable AI techniques. The system integrates Gradient Boosting Machines, Random Forests, XGBoost, and Isolation Forest models, enriched with SHAP-based interpretability and feature attribution analysis. It processes heterogeneous claim data—encompassing patient, provider, and cost-risk attributes—to generate probabilistic inferences, support adaptive model retraining, and perform behavioral risk profiling. Implemented with FastAPI and containerized for high-throughput inference, this framework represents a scalable, data-centric approach to fraud analytics and predictive healthcare intelligence.

## Endpoints

'POST' /'train' → accepts structured healthcare claim datasets for supervised learning and ensemble model retraining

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

## Deploy 
**Start command**
```
uvicorn app:app --host 0.0.0.0 --port $PORT
```
After deploy, call `/train` once with JSON records, then use `/predict`.

