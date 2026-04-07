"""
Data preprocessing utilities
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    """Unified data preprocessing for all models"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
    
    def preprocess_preeclampsia_data(self, data):
        """Preprocess data for preeclampsia models"""
        df = data.copy()
        df['Placental_Side_Encoded'] = self.label_encoder.fit_transform(df['Placental_Side'])
        
        feature_columns = ['Age', 'Height', 'Weight', 'BMI', 'Gravidity', 
                          'Systolic_BP', 'Diastolic_BP', 'Placental_Side_Encoded',
                          'Mean_UtA_PI', 'Left_Side_PI', 'Right_Side_PI']
        
        X = df[feature_columns]
        y = df['Preeclampsia']
        return X, y
    
    def preprocess_maternal_health_data(self, data):
        """Preprocess data for maternal health models"""
        df = data.copy()
        
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'RiskLevel':
                df[col] = self.label_encoder.fit_transform(df[col])
        
        feature_columns = [col for col in df.columns if col != 'RiskLevel']
        X = df[feature_columns]
        y = self.label_encoder.fit_transform(df['RiskLevel'])
        return X, y
    
    def split_and_scale(self, X, y, test_size=0.2):
        """Split and scale data"""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, y_train, y_test