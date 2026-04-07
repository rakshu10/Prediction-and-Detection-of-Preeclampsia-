"""
Unit tests for maternal health models
"""

import unittest
import numpy as np
import pandas as pd
from src.maternal_health.models import PreeclampsiaPredictor
from src.maternal_health.data import DataGenerator

class TestPreeclampsiaPredictor(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        self.predictor = PreeclampsiaPredictor()
        self.generator = DataGenerator()
        self.test_data = self.generator.generate_preeclampsia_dataset(100)
    
    def test_data_preprocessing(self):
        """Test data preprocessing"""
        X, y = self.predictor.preprocess_data(self.test_data)
        self.assertEqual(X.shape[0], 100)
        self.assertEqual(len(y), 100)
    
    def test_model_training(self):
        """Test model training"""
        X, y = self.predictor.preprocess_data(self.test_data)
        X_test, y_test, y_pred, y_pred_proba, metrics = self.predictor.train_model(X, y)
        
        self.assertIsNotNone(self.predictor.model)
        self.assertIn('accuracy', metrics)
        self.assertGreater(metrics['accuracy'], 0.5)
    
    def test_prediction(self):
        """Test prediction functionality"""
        X, y = self.predictor.preprocess_data(self.test_data)
        self.predictor.train_model(X, y)
        
        sample_patient = {
            'Age': 32, 'Height': 165.0, 'Weight': 70.0, 'BMI': 25.7,
            'Gravidity': 2, 'Systolic_BP': 145, 'Diastolic_BP': 95,
            'Placental_Side': 'Left', 'Mean_UtA_PI': 1.6,
            'Left_Side_PI': 1.4, 'Right_Side_PI': 1.5
        }
        
        result = self.predictor.predict(sample_patient)
        self.assertIn('prediction', result)
        self.assertIn(result['prediction'], ['Normal', 'Preeclampsia'])

if __name__ == '__main__':
    unittest.main()