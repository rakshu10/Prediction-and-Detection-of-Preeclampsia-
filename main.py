#!/usr/bin/env python3
"""
Main entry point for Maternal Health Prediction System
"""

import argparse
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from maternal_health.utils import Config, setup_logger
from maternal_health.data import DataLoader
from maternal_health.models import (
    PreeclampsiaPredictor, 
    MaternalHealthPredictor,
    AdvancedPreeclampsiaPredictor
)

def setup_environment():
    """Setup project environment"""
    Config.create_directories()
    logger = setup_logger("maternal_health", Config.LOG_DIR / "app.log")
    return logger

def train_models(logger):
    """Train all models with real datasets"""
    logger.info("Starting model training with real datasets...")
    
    loader = DataLoader()
    
    try:
        maternal_data = loader.load_maternal_health_risk()
        logger.info(f"Loaded maternal health dataset with {len(maternal_data)} samples")
        
        maternal_predictor = MaternalHealthPredictor()
        X_m, y_m = maternal_predictor.preprocess_data(maternal_data)
        maternal_predictor.train_models(X_m, y_m)
        maternal_predictor.save_model(Config.MODEL_DIR / "maternal_health_model.pkl")
        
        logger.info("Model training completed!")
    except FileNotFoundError as e:
        logger.error(f"Dataset not found: {e}")
        print(loader.download_instructions())

def run_web_app():
    """Launch web application"""
    import streamlit.web.cli as stcli
    sys.argv = ["streamlit", "run", "src/maternal_health/web/app.py"]
    sys.exit(stcli.main())

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Maternal Health Prediction System")
    parser.add_argument("--train", action="store_true", help="Train models")
    parser.add_argument("--web", action="store_true", help="Launch web app")
    parser.add_argument("--test", action="store_true", help="Run tests")
    
    args = parser.parse_args()
    
    logger = setup_environment()
    
    if args.train:
        train_models(logger)
    elif args.web:
        run_web_app()
    elif args.test:
        import unittest
        loader = unittest.TestLoader()
        suite = loader.discover('tests')
        runner = unittest.TextTestRunner(verbosity=2)
        runner.run(suite)
    else:
        print("Maternal Health Prediction System")
        print("Usage:")
        print("  python main.py --train    # Train models")
        print("  python main.py --web      # Launch web app")
        print("  python main.py --test     # Run tests")

if __name__ == "__main__":
    main()