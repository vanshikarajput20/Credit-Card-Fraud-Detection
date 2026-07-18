from fastapi import FastAPI, HTTPException
from api.schemas import Transaction, PredictionResponse, BatchPredictionRequest, BatchPredictionResponse
from api.services import process_prediction, process_batch_predictions, get_model_and_scaler

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Production REST API for evaluating credit card transactions.",
    version="1.0.0"
)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Credit Card Fraud Detection API"}

@app.get("/health")
def health_check():
    try:
        get_model_and_scaler()
        return {"status": "healthy", "model_loaded": True}
    except Exception as e:
        return {"status": "unhealthy", "model_loaded": False, "error": str(e)}

@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    try:
        result = process_prediction(transaction.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict", response_model=BatchPredictionResponse)
def batch_predict(request: BatchPredictionRequest):
    try:
        results = process_batch_predictions(request.transactions)
        return {"predictions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model_info")
def model_info():
    try:
        model, scaler = get_model_and_scaler()
        return {
            "model_type": type(model).__name__,
            "features_expected": model.n_features_in_
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
