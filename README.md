# Credit Card Fraud Detection System

A production-quality, end-to-end Machine Learning pipeline and Streamlit application for predicting credit card fraud. Designed to simulate a real-world Fintech environment using modern MLOps practices.

## 🚀 Features

- **Automated Data Pipeline**: Cleans, scales, and validates data using `pandera`.
- **MLOps Tracking**: Uses `mlflow` to track experiments, log models, and store artifacts.
- **FastAPI Backend**: A robust, asynchronous REST API to serve model predictions and SHAP explanations.
- **Dockerized Architecture**: Easy deployment using Docker and `docker-compose`.
- **Class Imbalance Mitigation**: Uses SMOTE (Synthetic Minority Over-sampling Technique).
- **Explainable AI (XAI)**: Integrates SHAP for transparent, interpretable predictions.
- **Interactive UI**: A Streamlit web application providing single transaction risk assessment, batch CSV processing, and an analytics dashboard.

## 🏗 Architecture

```text
Credit-Card-Fraud-Detection/
├── api/                      # FastAPI backend logic
├── app/                      # Streamlit UI frontend
├── config/                   # YAML configurations
├── data/                     
│   ├── raw/                  # Place 'creditcard.csv' here
│   └── processed/
├── logs/                     # Rotating application logs
├── mlruns/                   # MLflow experiment tracking
├── models/                   # Saved artifacts (fallback if not using MLflow)
├── notebooks/                # EDA and prototyping
├── reports/                  # Generated plots and metrics
├── src/                      # Core ML logic (preprocessing, training, evaluation)
├── tests/                    # Pytest unit tests
├── .github/workflows/        # CI/CD pipelines
├── Dockerfile                # Multi-stage build for services
├── docker-compose.yml        # Orchestration
├── requirements.txt
└── README.md
```

## ⚙️ Installation

### Option 1: Docker (Recommended)
1. Clone the repository and navigate to the project directory.
2. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/raw/creditcard.csv`.
3. Train the model locally first (see below) to generate `models/model.pkl`.
4. Run:
   ```bash
   docker-compose up --build
   ```
5. Access the UI at `http://localhost:8501` and the API at `http://localhost:8000/docs`.

### Option 2: Local Python Environment
1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/Credit-Card-Fraud-Detection.git
   cd Credit-Card-Fraud-Detection
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🧠 Usage

### 1. Train the Models
To run the full preprocessing, training, and evaluation pipeline:
```bash
python -m src.train
```
*This tracks experiments in MLflow (`mlruns/`) and saves the best model.*

### 2. Run the FastAPI Backend
```bash
uvicorn api.main:app --reload
```

### 3. Run the Streamlit Application
In a separate terminal (with the venv activated):
```bash
streamlit run app/streamlit_app.py
```

## 📊 Model Performance

Our pipeline optimizes for **ROC-AUC** to maximize the True Positive Rate while keeping False Positives low. Typical results on the Kaggle dataset:

| Model | ROC-AUC | F1-Score |
|---|---|---|
| **XGBoost** | ~0.98 | ~0.85 |
| LightGBM | ~0.97 | ~0.84 |
| CatBoost | ~0.98 | ~0.86 |
| Random Forest | ~0.95 | ~0.82 |
| Logistic Regression | ~0.94 | ~0.73 |

## 🧪 Testing
Run the test suite using:
```bash
pytest tests/
```