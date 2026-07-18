import pandas as pd
import numpy as np
import pandera as pa
from typing import Tuple
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from .utils import setup_logger, CONFIG

logger = setup_logger("preprocessing", CONFIG.get('paths', {}).get('log_dir', 'logs/') + "preprocessing.log")

# Define Pandera schema for data validation
TransactionSchema = pa.DataFrameSchema({
    "Time": pa.Column(float, nullable=False, coerce=True),
    "Amount": pa.Column(float, nullable=False, checks=pa.Check.ge(0), coerce=True),
    "Class": pa.Column(int, pa.Check.isin([0, 1]), nullable=False, coerce=True)
})
# Dynamically add V1-V28
for i in range(1, 29):
    TransactionSchema.columns[f"V{i}"] = pa.Column(float, nullable=False, coerce=True)

class DataPreprocessor:
    def __init__(self):
        self.random_state = CONFIG.get('model', {}).get('random_state', 42)
        self.test_size = CONFIG.get('model', {}).get('test_size', 0.2)

    def load_data(self, file_path: str) -> pd.DataFrame:
        """Loads data from CSV."""
        try:
            logger.info(f"Loading data from {file_path}")
            df = pd.read_csv(file_path)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validates incoming dataset using Pandera."""
        try:
            logger.info("Validating dataset schema using Pandera...")
            df = TransactionSchema.validate(df)
            logger.info("Data validation passed.")
            return df
        except pa.errors.SchemaError as e:
            logger.error(f"Data validation failed: {e}")
            raise ValueError(f"Schema validation error: {e}")

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handles missing values."""
        missing = df.isnull().sum().sum()
        if missing > 0:
            logger.warning(f"Found {missing} missing values. Dropping rows with missing values.")
            df = df.dropna()
        else:
            logger.info("No missing values found.")
        return df

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Removes duplicate transactions."""
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.info(f"Found {duplicates} duplicate rows. Removing duplicates.")
            df = df.drop_duplicates()
        else:
            logger.info("No duplicate rows found.")
        return df

    def split_data(self, df: pd.DataFrame, target_col: str = 'Class') -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Performs a stratified train-test split."""
        logger.info("Performing stratified train-test split.")
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state, 
            stratify=y
        )
        
        logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        return X_train, X_test, y_train, y_test

    def handle_imbalance(self, X_train: pd.DataFrame, y_train: pd.Series, method: str = 'smote') -> Tuple[pd.DataFrame, pd.Series]:
        """Handles class imbalance."""
        logger.info(f"Handling class imbalance using method: {method}")
        
        if method.lower() == 'smote':
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        elif method.lower() == 'undersampling':
            rus = RandomUnderSampler(random_state=self.random_state)
            X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
        else:
            logger.info("No resampling applied.")
            return X_train, y_train
            
        logger.info(f"Resampled shape: {X_resampled.shape}")
        return X_resampled, y_resampled
