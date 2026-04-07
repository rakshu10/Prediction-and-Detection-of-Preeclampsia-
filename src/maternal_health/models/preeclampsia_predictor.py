import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from feature_selection import AdvancedFeatureSelector, ImperialistCompetitiveAlgorithm, SPDClustering

class PreeclampsiaPredictor:
    def __init__(self, use_advanced_features=False, feature_method='ica'):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.use_advanced_features = use_advanced_features
        self.feature_method = feature_method
        self.feature_selector = None
        self.advanced_selector = None
        
    def preprocess_data(self, data):
        """Preprocess the dataset"""
        df = data.copy()
        
        # Encode categorical variables
        df['Placental_Side_Encoded'] = self.label_encoder.fit_transform(df['Placental_Side'])
        
        # Select features - use all available features for large dataset
        base_features = ['Age', 'Height', 'Weight', 'BMI', 'Gravidity', 
                        'Systolic_BP', 'Diastolic_BP', 'Placental_Side_Encoded',
                        'Mean_UtA_PI', 'Left_Side_PI', 'Right_Side_PI']
        
        # Add enhanced features if available (for large dataset)
        enhanced_features = ['Parity', 'Proteinuria', 'Uric_Acid', 'Platelet_Count']
        available_features = [f for f in base_features + enhanced_features if f in df.columns]
        
        X = df[available_features]
        y = df['Preeclampsia']
        
        self.feature_names = available_features
        print(f"Using {len(available_features)} features: {available_features}")
        return X, y
    
    def train_model(self, X, y):
        """Train KNN model with hyperparameter tuning and optional advanced feature selection"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Apply advanced feature selection if enabled
        if self.use_advanced_features:
            print(f"\nApplying {self.feature_method.upper()} feature selection...")
            
            if self.feature_method == 'ica':
                self.feature_selector = ImperialistCompetitiveAlgorithm(
                    n_countries=30, n_imperialists=8, n_epochs=20, selection_ratio=0.5
                )
            elif self.feature_method == 'spd':
                self.feature_selector = SPDClustering(correlation_threshold=0.7)
            elif self.feature_method == 'comparison':
                # Run comparison of all methods
                self.advanced_selector = AdvancedFeatureSelector()
                results = self.advanced_selector.compare_methods(X_train_scaled, y_train)
                best_method, best_result = self.advanced_selector.get_best_method()
                print(f"Best method: {best_method} with AUC: {(best_result['rf_auc'] + best_result['svm_auc'])/2:.4f}")
                self.feature_selector = best_result['transformer']
            
            if self.feature_selector is not None:
                if hasattr(self.feature_selector, 'fit'):
                    X_train_scaled = self.feature_selector.fit_transform(X_train_scaled, y_train)
                    X_test_scaled = self.feature_selector.transform(X_test_scaled)
                else:
                    X_train_scaled = self.feature_selector.fit_transform(X_train_scaled)
                    X_test_scaled = self.feature_selector.transform(X_test_scaled)
                
                print(f"Features reduced from {X.shape[1]} to {X_train_scaled.shape[1]}")
        
        # Hyperparameter tuning
        param_grid = {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan', 'minkowski']
        }
        
        knn = KNeighborsClassifier()
        grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train_scaled, y_train)
        
        self.model = grid_search.best_estimator_
        
        # Predictions
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        print("Best Parameters:", grid_search.best_params_)
        print("\nModel Performance:")
        for metric, value in metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Preeclampsia']))
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)
        
        return X_test_scaled, y_test, y_pred, y_pred_proba, metrics
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Preeclampsia'],
                   yticklabels=['Normal', 'Preeclampsia'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/confusion_matrix.png')
        plt.show()
    
    def predict(self, patient_data):
        """Make prediction for new patient data"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Ensure patient_data is in correct format
        if isinstance(patient_data, dict):
            patient_df = pd.DataFrame([patient_data])
        else:
            patient_df = patient_data.copy()
        
        # Encode placental side if present
        if 'Placental_Side' in patient_df.columns:
            patient_df['Placental_Side_Encoded'] = self.label_encoder.transform(patient_df['Placental_Side'])
        
        # Handle missing enhanced features by setting defaults
        enhanced_defaults = {
            'Parity': 0,
            'Proteinuria': 0.1,
            'Uric_Acid': 4.5,
            'Platelet_Count': 250
        }
        
        for feature, default_value in enhanced_defaults.items():
            if feature in self.feature_names and feature not in patient_df.columns:
                patient_df[feature] = default_value
        
        # Select only available features
        available_features = [f for f in self.feature_names if f in patient_df.columns]
        X_patient = patient_df[available_features]
        
        # If missing features, pad with defaults
        if len(available_features) < len(self.feature_names):
            missing_features = [f for f in self.feature_names if f not in available_features]
            for feature in missing_features:
                if feature in enhanced_defaults:
                    X_patient[feature] = enhanced_defaults[feature]
                else:
                    X_patient[feature] = 0
        
        # Reorder columns to match training order
        X_patient = X_patient[self.feature_names]
        
        # Scale features
        X_patient_scaled = self.scaler.transform(X_patient)
        
        # Apply feature selection if used during training
        if self.feature_selector is not None:
            try:
                X_patient_transformed = self.feature_selector.transform(X_patient_scaled)
                # Check if feature selection removed all features
                if X_patient_transformed.shape[1] > 0:
                    X_patient_scaled = X_patient_transformed
                # If no features left, use original scaled data
            except:
                # If feature selection fails, use original scaled data
                pass
        
        # Make prediction
        prediction = self.model.predict(X_patient_scaled)[0]
        probability = self.model.predict_proba(X_patient_scaled)[0]
        
        return {
            'prediction': 'Preeclampsia' if prediction == 1 else 'Normal',
            'probability_normal': probability[0],
            'probability_preeclampsia': probability[1],
            'risk_level': 'High' if probability[1] > 0.7 else 'Medium' if probability[1] > 0.3 else 'Low'
        }
    
    def save_model(self, filepath):
        """Save trained model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'feature_selector': self.feature_selector,
            'use_advanced_features': self.use_advanced_features,
            'feature_method': self.feature_method
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        self.feature_selector = model_data.get('feature_selector', None)
        self.use_advanced_features = model_data.get('use_advanced_features', False)
        self.feature_method = model_data.get('feature_method', 'none')
        print(f"Model loaded from {filepath}")

def main():
    # Load largest dataset
    try:
        data = pd.read_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/datasets/large_preeclampsia_dataset.csv')
        print(f"Loaded large dataset with {len(data)} samples")
    except FileNotFoundError:
        print("Large dataset not found. Generating...")
        from ..data.data_generator import DataGenerator
        data = DataGenerator.generate_large_preeclampsia_dataset(15000)
        data.to_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/datasets/large_preeclampsia_dataset.csv', index=False)
    
    print("\n" + "="*60)
    print("PREECLAMPSIA DETECTION WITH ADVANCED FEATURE SELECTION")
    print("="*60)
    
    # Train models with different feature selection methods
    methods = [
        ('baseline', False, 'none'),
        ('ica', True, 'ica'),
        ('spd', True, 'spd')
    ]
    
    results_comparison = {}
    
    for method_name, use_advanced, feature_method in methods:
        print(f"\n--- Training with {method_name.upper()} method ---")
        
        predictor = PreeclampsiaPredictor(
            use_advanced_features=use_advanced, 
            feature_method=feature_method
        )
        X, y = predictor.preprocess_data(data)
        X_test, y_test, y_pred, y_pred_proba, metrics = predictor.train_model(X, y)
        
        results_comparison[method_name] = metrics
        
        # Save model with method name
        model_path = f'/Users/jayadevjigajinni/Desktop/Rakshu_Project/preeclampsia_model_{method_name}.pkl'
        predictor.save_model(model_path)
    
    # Compare results
    print("\n" + "="*60)
    print("PERFORMANCE COMPARISON")
    print("="*60)
    
    comparison_df = pd.DataFrame(results_comparison).T
    print(comparison_df.round(4))
    
    # Find best method
    best_method = comparison_df['f1_score'].idxmax()
    print(f"\nBest performing method: {best_method.upper()}")
    print(f"F1-Score: {comparison_df.loc[best_method, 'f1_score']:.4f}")
    
    # Test prediction with sample data using best model
    best_predictor = PreeclampsiaPredictor(
        use_advanced_features=best_method != 'baseline',
        feature_method=best_method if best_method != 'baseline' else 'none'
    )
    best_predictor.load_model(f'/Users/jayadevjigajinni/Desktop/Rakshu_Project/preeclampsia_model_{best_method}.pkl')
    
    sample_patient = {
        'Age': 32,
        'Height': 165.0,
        'Weight': 70.0,
        'BMI': 25.7,
        'Gravidity': 2,
        'Systolic_BP': 145,
        'Diastolic_BP': 95,
        'Placental_Side': 'Left',
        'Mean_UtA_PI': 1.6,
        'Left_Side_PI': 1.4,
        'Right_Side_PI': 1.5
    }
    
    result = best_predictor.predict(sample_patient)
    print(f"\nSample Prediction (using {best_method.upper()}):")
    print(f"Patient Data: {sample_patient}")
    print(f"Prediction: {result}")

if __name__ == "__main__":
    # Also run feature selection comparison
    print("Running feature selection comparison...")
    try:
        from feature_selection import main as feature_main
        feature_main()
    except Exception as e:
        print(f"Feature selection comparison failed: {e}")
    
    print("\nRunning main model training...")
    main()