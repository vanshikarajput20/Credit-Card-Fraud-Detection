import os
import logging
from logging.handlers import RotatingFileHandler
import joblib
import random
import numpy as np
import yaml
from typing import Any

def load_config(config_path: str = "config/config.yaml") -> dict:
    """Loads configuration from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# Load config once and expose as a global variable
try:
    CONFIG = load_config()
except FileNotFoundError:
    # Fallback for some tests or scripts running from different working directories
    try:
        CONFIG = load_config("../config/config.yaml")
    except FileNotFoundError:
        CONFIG = {}

def setup_logger(name: str, log_file: str = None, level=logging.INFO) -> logging.Logger:
    """Sets up a professional logger with rotating file handler."""
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            # 5 MB max per file, keep 3 backups
            fh = RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=3)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
            
    return logger

def set_seed(seed: int = 42):
    """Sets the random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def save_object(obj: Any, file_path: str):
    """Saves a Python object using joblib."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(obj, file_path)

def load_object(file_path: str) -> Any:
    """Loads a Python object using joblib."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    return joblib.load(file_path)

def ensure_dirs(dirs: list):
    """Ensures that a list of directories exists."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def setup_project():
    """Ensures all necessary project directories exist."""
    dirs = [
        CONFIG.get('paths', {}).get('processed_data_dir', 'data/processed/'),
        CONFIG.get('paths', {}).get('model_dir', 'models/'),
        CONFIG.get('paths', {}).get('report_dir', 'reports/'),
        CONFIG.get('paths', {}).get('log_dir', 'logs/')
    ]
    ensure_dirs(dirs)
