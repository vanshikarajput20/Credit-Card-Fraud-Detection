import pandas as pd
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler
from .utils import setup_logger, save_object, CONFIG
import os

logger = setup_logger("feature_engineering", CONFIG.get('paths', {}).get('log_dir', 'logs/') + "feature_engineering.log")

class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model_dir = CONFIG.get('paths', {}).get('model_dir', 'models/')

    def scale_features(self, X_train: pd.DataFrame, X_test: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Scales features using StandardScaler."""
        logger.info("Scaling features using StandardScaler.")
        
        cols_to_scale = ['Time', 'Amount']
        cols_to_scale = [col for col in cols_to_scale if col in X_train.columns]
        
        if not cols_to_scale:
            logger.warning("No columns found to scale.")
            return X_train, X_test
            
        X_train_scaled = X_train.copy()
        X_train_scaled[cols_to_scale] = self.scaler.fit_transform(X_train[cols_to_scale])
        
        X_test_scaled = None
        if X_test is not None:
            X_test_scaled = X_test.copy()
            X_test_scaled[cols_to_scale] = self.scaler.transform(X_test[cols_to_scale])
            
        scaler_path = os.path.join(self.model_dir, "scaler.pkl")
        save_object(self.scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
        
        return X_train_scaled, X_test_scaled
