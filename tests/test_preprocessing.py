import pytest
import pandas as pd
from src.preprocessing import DataPreprocessor

@pytest.fixture
def dummy_data():
    return pd.DataFrame({
        "Time": [0.0, 1.0],
        "Amount": [10.0, 20.0],
        "V1": [0.1, 0.2],
        "Class": [0, 1]
    })

def test_handle_missing_values(dummy_data):
    # Introduce NaN
    df = dummy_data.copy()
    df.loc[0, "Amount"] = None
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.handle_missing_values(df)
    assert len(df_clean) == 1
    assert not df_clean.isnull().any().any()

def test_remove_duplicates(dummy_data):
    df = pd.concat([dummy_data, dummy_data.iloc[[0]]], ignore_index=True)
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.remove_duplicates(df)
    assert len(df_clean) == 2

def test_split_data(dummy_data):
    preprocessor = DataPreprocessor()
    preprocessor.test_size = 0.5
    
    # Needs more data for stratify to work reliably in test
    large_df = pd.DataFrame({
        "Time": list(range(10)),
        "Amount": list(range(10)),
        "Class": [0]*5 + [1]*5
    })
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(large_df)
    assert len(X_train) == 5
    assert len(X_test) == 5
