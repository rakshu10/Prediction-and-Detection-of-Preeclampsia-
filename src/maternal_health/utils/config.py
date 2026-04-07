"""
Configuration management
"""

import os
from pathlib import Path

class Config:
    """Configuration settings for the maternal health system"""
    
    # Paths
    PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "assets" / "datasets"
    MODEL_DIR = PROJECT_ROOT / "assets" / "models"
    IMAGE_DIR = PROJECT_ROOT / "assets" / "images"
    LOG_DIR = PROJECT_ROOT / "logs"
    
    # Model settings
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    CV_FOLDS = 5
    
    # Performance thresholds
    MIN_ACCURACY = 0.7
    MIN_AUC = 0.75
    
    # File paths
    PREECLAMPSIA_DATASET = DATA_DIR / "preeclampsia_dataset.csv"
    MATERNAL_HEALTH_DATASET = DATA_DIR / "maternal_health_dataset.csv"
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        for dir_path in [cls.DATA_DIR, cls.MODEL_DIR, cls.IMAGE_DIR, cls.LOG_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)