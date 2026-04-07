import pandas as pd
import os

class DataLoader:
    """Load real maternal health datasets"""
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    DATA_DIR = os.path.join(BASE_DIR, 'assets', 'datasets')
    
    @staticmethod
    def load_maternal_health_risk():
        """Load Maternal Health Risk dataset from UCI/Kaggle
        Source: https://www.kaggle.com/datasets/csafrit2/maternal-health-risk-data
        """
        filepath = os.path.join(DataLoader.DATA_DIR, 'Maternal Health Risk Data Set.csv')
        if os.path.exists(filepath):
            return pd.read_csv(filepath)
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please download from Kaggle.")
    
    @staticmethod
    def download_instructions():
        """Print instructions for downloading datasets"""
        return """
Please download the following datasets:

1. Maternal Health Risk Data:
   - Source: https://www.kaggle.com/datasets/csafrit2/maternal-health-risk-data
   - File: Maternal Health Risk Data Set.csv
   - Place in: assets/datasets/
   - Features: Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate, RiskLevel
        """
