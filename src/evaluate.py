import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import shap
import os
import mlflow
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve
)
from .utils import setup_logger, CONFIG

logger = setup_logger("evaluate", CONFIG.get('paths', {}).get('log_dir', 'logs/') + "evaluate.log")

class ModelEvaluator:
    def __init__(self):
        self.report_dir = CONFIG.get('paths', {}).get('report_dir', 'reports/')
        self.random_state = CONFIG.get('model', {}).get('random_state', 42)

    def evaluate_model(self, model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> dict:
        """Evaluates a model and returns various metrics."""
        logger.info(f"Evaluating model: {model_name}")
        
        y_pred = model.predict(X_test)
        
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = y_pred
            
        metrics = {
            'Accuracy': float(accuracy_score(y_test, y_pred)),
            'Precision': float(precision_score(y_test, y_pred)),
            'Recall': float(recall_score(y_test, y_pred)),
            'F1_Score': float(f1_score(y_test, y_pred)),
            'ROC_AUC': float(roc_auc_score(y_test, y_proba)),
            'PR_AUC': float(average_precision_score(y_test, y_proba))
        }
        
        logger.info(f"Metrics for {model_name}: {metrics}")
        
        cm_path = self.plot_confusion_matrix(y_test, y_pred, model_name)
        roc_path = self.plot_roc_curve(y_test, y_proba, model_name)
        
        # Log to MLflow if active run
        if mlflow.active_run():
            mlflow.log_metrics({f"{model_name}_{k}": v for k, v in metrics.items()})
            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(roc_path)
        
        return metrics

    def plot_confusion_matrix(self, y_test, y_pred, model_name) -> str:
        """Generates and saves confusion matrix plot."""
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        file_path = os.path.join(self.report_dir, f"{model_name.replace(' ', '_').lower()}_confusion_matrix.png")
        plt.tight_layout()
        plt.savefig(file_path)
        plt.close()
        return file_path

    def plot_roc_curve(self, y_test, y_proba, model_name) -> str:
        """Generates and saves ROC curve plot."""
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc='lower right')
        
        file_path = os.path.join(self.report_dir, f"{model_name.replace(' ', '_').lower()}_roc_curve.png")
        plt.tight_layout()
        plt.savefig(file_path)
        plt.close()
        return file_path

    def generate_shap_plots(self, model, X_train, X_test, model_name):
        """Generates and saves SHAP plots."""
        try:
            logger.info(f"Generating SHAP plots for {model_name}")
            
            X_sample = shap.sample(X_train, 100)
            explainer = shap.Explainer(model, X_sample)
            
            X_test_sample = X_test.sample(min(len(X_test), 200), random_state=self.random_state)
            shap_values = explainer(X_test_sample)
            
            summary_path = os.path.join(self.report_dir, "shap_summary.png")
            plt.figure()
            shap.summary_plot(shap_values, X_test_sample, show=False)
            plt.tight_layout()
            plt.savefig(summary_path)
            plt.close()
            
            importance_path = os.path.join(self.report_dir, "feature_importance.png")
            plt.figure()
            shap.plots.bar(shap_values, show=False)
            plt.tight_layout()
            plt.savefig(importance_path)
            plt.close()
            
            if mlflow.active_run():
                mlflow.log_artifact(summary_path)
                mlflow.log_artifact(importance_path)
                
            logger.info("SHAP plots generated successfully.")
        except Exception as e:
            logger.error(f"Error generating SHAP plots: {e}")
