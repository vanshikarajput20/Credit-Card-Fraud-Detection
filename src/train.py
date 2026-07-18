import os
import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import mlflow.catboost
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src.utils import setup_logger, set_seed, save_object, CONFIG, setup_project
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.evaluate import ModelEvaluator

logger = setup_logger("train", CONFIG.get('paths', {}).get('log_dir', 'logs/') + "train.log")

class ModelTrainer:
    def __init__(self):
        self.random_state = CONFIG.get('model', {}).get('random_state', 42)
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=self.random_state),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1),
            'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=self.random_state, n_jobs=-1),
            'LightGBM': LGBMClassifier(random_state=self.random_state, n_jobs=-1),
            'CatBoost': CatBoostClassifier(verbose=0, random_state=self.random_state, thread_count=-1)
        }
        self.evaluator = ModelEvaluator()

    def train_and_evaluate_all(self, X_train, y_train, X_test, y_test):
        """Trains all models, evaluates them, and returns a DataFrame of metrics."""
        results = []
        best_auc = 0
        best_model = None
        best_model_name = ""
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            # Start MLflow run for each model
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_param("model_name", name)
                
                model.fit(X_train, y_train)
                metrics = self.evaluator.evaluate_model(model, X_test, y_test, name)
                results.append(metrics)
                
                # Log model
                if name == 'XGBoost':
                    mlflow.xgboost.log_model(model, "model")
                elif name == 'LightGBM':
                    mlflow.lightgbm.log_model(model, "model")
                elif name == 'CatBoost':
                    mlflow.catboost.log_model(model, "model")
                else:
                    mlflow.sklearn.log_model(model, "model")
                
                # We can store the metrics to identify the best model
                metrics['Model'] = name
                
                if metrics['ROC_AUC'] > best_auc:
                    best_auc = metrics['ROC_AUC']
                    best_model = model
                    best_model_name = name
                
        results_df = pd.DataFrame(results).sort_values(by='ROC_AUC', ascending=False)
        logger.info(f"Model Comparison:\n{results_df}")
        
        return best_model, best_model_name, results_df

def run_pipeline():
    setup_project()
    set_seed()
    
    # MLflow Setup
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("Credit_Card_Fraud_Detection")
    
    data_path = CONFIG.get('paths', {}).get('raw_data', 'data/raw/creditcard.csv')
    if not os.path.exists(data_path):
        logger.error(f"Data file not found at {data_path}. Please download the Kaggle dataset.")
        return
        
    with mlflow.start_run(run_name="Full Pipeline"):
        mlflow.log_params(CONFIG['model'])
        
        # Preprocessing
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(data_path)
        df = preprocessor.validate_data(df)
        df = preprocessor.handle_missing_values(df)
        df = preprocessor.remove_duplicates(df)
        
        # Train-test split
        X_train, X_test, y_train, y_test = preprocessor.split_data(df)
        
        # Feature Engineering
        engineer = FeatureEngineer()
        X_train_scaled, X_test_scaled = engineer.scale_features(X_train, X_test)
        
        # Handle Imbalance
        sampling_strategy = CONFIG.get('model', {}).get('sampling_strategy', 'smote')
        X_train_resampled, y_train_resampled = preprocessor.handle_imbalance(X_train_scaled, y_train, method=sampling_strategy)
        
        # Training
        trainer = ModelTrainer()
        best_model, best_model_name, results_df = trainer.train_and_evaluate_all(
            X_train_resampled, y_train_resampled, X_test_scaled, y_test
        )
        
        # Save best model globally for FastAPI/Streamlit fallback
        model_path = os.path.join(CONFIG.get('paths', {}).get('model_dir', 'models/'), "model.pkl")
        save_object(best_model, model_path)
        logger.info(f"Best model ({best_model_name}) saved to {model_path}")
        
        mlflow.log_param("best_model", best_model_name)
        
        if best_model_name in ['XGBoost', 'LightGBM', 'CatBoost', 'Random Forest']:
            trainer.evaluator.generate_shap_plots(best_model, X_train_scaled, X_test_scaled, best_model_name)

if __name__ == "__main__":
    run_pipeline()
