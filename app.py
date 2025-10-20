import os
import pickle
from typing import Dict, List, Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score

MODEL_PATH = os.environ.get("MODEL_PATH", "hf_model.pkl")
META_PATH  = os.environ.get("META_PATH", "hf_meta.pkl")

app = FastAPI(
    title="Healthcare Fraud Detection API",
    description="Ensemble ML API for claim-level fraud scoring using arbitrary tabular features (JSON).",
    version="1.0.0",
)

class TrainPayload(BaseModel):
    records: List[Dict[str, Any]] = Field(..., description="List of training examples as dictionaries. Must include the target field.")
    target: str = Field("label", description="Name of the binary target field (0/1). Default is 'label'.")

class TrainResponse(BaseModel):
    n_samples: int
    n_features: int
    auc: float
    accuracy: float
    target: str
    feature_example_keys: List[str]

class PredictPayload(BaseModel):
    features: Dict[str, Any]

class PredictResponse(BaseModel):
    probability_fraud: float
    predicted_label: int

def _save(model, meta):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)

def _load():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    return model, meta

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/train", response_model=TrainResponse)
def train(payload: TrainPayload):
    records = payload.records
    target = payload.target

    if not records:
        raise ValueError("No records provided. Provide at least one record with the target field.")

    # Build X and y
    X_dicts = []
    y = []
    for r in records:
        if target not in r:
            raise ValueError(f"Target field '{target}' missing in a record.")
        y.append(int(r[target]))
        x = {k: v for k, v in r.items() if k != target}
        X_dicts.append(x)

    # Vectorizer
    dv = DictVectorizer(sparse=False)

    # Branch 1: Logistic Regression
    logit = Pipeline([
        ("vec", dv),
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(max_iter=200))
    ])

    # Branch 2: RandomForest (clone vectorizer)
    from sklearn.base import clone
    rf = Pipeline([
        ("vec", clone(dv)),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    model = VotingClassifier(
        estimators=[("logit", logit), ("rf", rf)],
        voting="soft",
        weights=[1.0, 1.0]
    )

    model.fit(X_dicts, np.array(y))

    # Quick metrics on train set (for demonstration)
    proba = model.predict_proba(X_dicts)[:, 1]
    preds = (proba >= 0.5).astype(int)
    auc = float(roc_auc_score(y, proba)) if len(set(y)) == 2 else 1.0
    acc = float(accuracy_score(y, preds))

    meta = {"target": target, "feature_keys": list(X_dicts[0].keys())}
    _save(model, meta)

    return TrainResponse(
        n_samples=len(y),
        n_features=len(meta["feature_keys"]),
        auc=round(auc, 4),
        accuracy=round(acc, 4),
        target=target,
        feature_example_keys=meta["feature_keys"]
    )

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictPayload):
    model, meta = _load()
    x = payload.features
    p = float(model.predict_proba([x])[0, 1])
    return PredictResponse(probability_fraud=round(p, 6), predicted_label=int(p >= 0.5))