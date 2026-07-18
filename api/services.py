import pandas as pd
import joblib
import os
from src.utils import CONFIG

# Load model and scaler lazily
_model = None
_scaler = None

def get_model_and_scaler():
    global _model, _scaler
    if _model is None or _scaler is None:
        model_dir = CONFIG.get('paths', {}).get('model_dir', 'models/')
        try:
            _model = joblib.load(os.path.join(model_dir, 'model.pkl'))
            _scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
        except FileNotFoundError:
            raise RuntimeError("Model or Scaler not found. Train the model first.")
    return _model, _scaler

def determine_risk(proba: float) -> tuple:
    if proba < 0.2:
        return "LOW RISK", "Approve transaction. No further action required."
    elif proba < 0.5:
        return "MEDIUM RISK", "Flag for secondary review. Check customer history."
    elif proba < 0.8:
        return "HIGH RISK", "Hold transaction. Send verification SMS to customer."
    else:
        return "VERY HIGH RISK", "DECLINE TRANSACTION. Block card and notify fraud department immediately."

def process_prediction(transaction_dict: dict) -> dict:
    model, scaler = get_model_and_scaler()
    
    df = pd.DataFrame([transaction_dict])
    cols_to_scale = ['Time', 'Amount']
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    
    proba = float(model.predict_proba(df)[0, 1])
    risk_level, action = determine_risk(proba)
    confidence = max(proba, 1 - proba)
    
    return {
        "fraud_probability": proba,
        "risk_level": risk_level,
        "confidence_score": confidence,
        "suggested_action": action
    }

def process_batch_predictions(transactions: list) -> list:
    model, scaler = get_model_and_scaler()
    
    df = pd.DataFrame([t.model_dump() for t in transactions])
    cols_to_scale = ['Time', 'Amount']
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    
    probas = model.predict_proba(df)[:, 1]
    
    results = []
    for proba in probas:
        p = float(proba)
        risk_level, action = determine_risk(p)
        confidence = max(p, 1 - p)
        results.append({
            "fraud_probability": p,
            "risk_level": risk_level,
            "confidence_score": confidence,
            "suggested_action": action
        })
    return results
