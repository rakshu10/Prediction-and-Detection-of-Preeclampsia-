import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

class EnhancedMaternalHealthPredictor:
    """
    Enhanced Maternal Health Risk Predictor based on Thakkar et al. research
    Features: SMOTE for class imbalance, hyperparameter tuning, 94.26% target accuracy
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.smote = SMOTE(random_state=42)
        
    def preprocess_data(self, data):
        """Enhanced preprocessing with SMOTE and feature selection"""
        df = data.copy()
        
        # Feature selection - remove DiastolicBP as per paper
        if 'DiastolicBP' in df.columns:
            df = df.drop('DiastolicBP', axis=1)
            print("Removed DiastolicBP feature as per research findings")
        
        # Handle categorical variables
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'RiskLevel':
                df[col] = self.label_encoder.fit_transform(df[col])
        
        # Select features
        feature_columns = [col for col in df.columns if col != 'RiskLevel']
        X = df[feature_columns]
        
        # Encode target variable
        y = self.label_encoder.fit_transform(df['RiskLevel'])
        
        self.feature_names = feature_columns
        
        print(f"Original dataset shape: {X.shape}")
        print(f"Original class distribution: {np.bincount(y)}")
        
        # Apply SMOTE for class imbalance
        X_balanced, y_balanced = self.smote.fit_resample(X, y)
        
        print(f"After SMOTE shape: {X_balanced.shape}")
        print(f"After SMOTE class distribution: {np.bincount(y_balanced)}")
        
        return X_balanced, y_balanced
    
    def train_model(self, X, y):
        """Train Random Forest with hyperparameter tuning"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Hyperparameter tuning with Grid Search
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        print("Performing hyperparameter tuning...")
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            rf, param_grid, 
            cv=5, 
            scoring='accuracy', 
            n_jobs=-1, 
            verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        self.model = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        # Predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        print(f"\nModel Performance:")
        print(f"Accuracy: {accuracy:.4f} (Target: 94.26%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        print(f"\nClassification Report:")
        risk_levels = self.label_encoder.classes_
        print(classification_report(y_test, y_pred, target_names=risk_levels))
        
        # Plot results
        self.plot_confusion_matrix(y_test, y_pred)
        self.plot_feature_importance()
        self.plot_performance_metrics(metrics)
        
        return X_test_scaled, y_test, y_pred, metrics
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot normalized confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title('Normalized Confusion Matrix - Enhanced Random Forest')
        plt.ylabel('Actual Risk Level')
        plt.xlabel('Predicted Risk Level')
        plt.tight_layout()
        plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/enhanced_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self):
        """Plot feature importance from Random Forest"""
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            plt.figure(figsize=(10, 6))
            plt.title('Feature Importance - Enhanced Random Forest')
            bars = plt.bar(range(len(importances)), importances[indices])
            plt.xticks(range(len(importances)), [self.feature_names[i] for i in indices], rotation=45)
            plt.ylabel('Importance Score')
            
            # Add value labels on bars
            for bar, importance in zip(bars, importances[indices]):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                        f'{importance:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/enhanced_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def plot_performance_metrics(self, metrics):
        """Plot performance metrics comparison"""
        plt.figure(figsize=(10, 6))
        
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        bars = plt.bar(metric_names, metric_values, alpha=0.8, color=['blue', 'green', 'orange', 'red'])
        plt.title('Enhanced Model Performance Metrics')
        plt.ylabel('Score')
        plt.ylim(0, 1)
        
        # Add target line for accuracy
        plt.axhline(y=0.9426, color='red', linestyle='--', label='Target Accuracy (94.26%)')
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/enhanced_performance.png', dpi=300, bbox_inches='tight')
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
        
        # Remove DiastolicBP if present
        if 'DiastolicBP' in patient_df.columns:
            patient_df = patient_df.drop('DiastolicBP', axis=1)
        
        # Select features
        X_patient = patient_df[self.feature_names]
        
        # Scale features
        X_patient_scaled = self.scaler.transform(X_patient)
        
        # Make prediction
        prediction = self.model.predict(X_patient_scaled)[0]
        probabilities = self.model.predict_proba(X_patient_scaled)[0]
        
        # Get risk level names
        risk_levels = self.label_encoder.classes_
        predicted_risk = risk_levels[prediction]
        
        # Create probability dictionary
        prob_dict = {risk_levels[i]: prob for i, prob in enumerate(probabilities)}
        
        return {
            'predicted_risk': predicted_risk,
            'probabilities': prob_dict,
            'confidence': max(probabilities),
            'model_type': 'Enhanced Random Forest (Thakkar et al.)'
        }
    
    def save_model(self, filepath):
        """Save trained model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'smote': self.smote
        }
        joblib.dump(model_data, filepath)
        print(f"Enhanced maternal health model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        self.smote = model_data.get('smote', SMOTE(random_state=42))
        print(f"Enhanced maternal health model loaded from {filepath}")

def generate_enhanced_maternal_dataset(n_samples=1014):
    """Generate dataset matching the paper's specifications"""
    np.random.seed(42)
    
    # Generate features based on the paper
    age = np.random.normal(28, 8, n_samples)
    age = np.clip(age, 15, 45)
    
    systolic_bp = np.random.normal(120, 20, n_samples)
    systolic_bp = np.clip(systolic_bp, 80, 200)
    
    diastolic_bp = np.random.normal(80, 15, n_samples)
    diastolic_bp = np.clip(diastolic_bp, 50, 120)
    
    # Blood sugar (BS) in mmol/L
    blood_sugar = np.random.normal(5.5, 2.0, n_samples)
    blood_sugar = np.clip(blood_sugar, 3.0, 15.0)
    
    # Body temperature
    body_temp = np.random.normal(98.6, 1.5, n_samples)
    body_temp = np.clip(body_temp, 96.0, 102.0)
    
    # Heart rate
    heart_rate = np.random.normal(80, 15, n_samples)
    heart_rate = np.clip(heart_rate, 60, 120)
    
    # Create imbalanced risk levels as per paper (40% low, 33.1% medium, 26.8% high)
    risk_scores = (
        (age > 35) * 0.3 +
        (age < 18) * 0.4 +
        (systolic_bp > 140) * 0.4 +
        (diastolic_bp > 90) * 0.3 +
        (blood_sugar > 7.0) * 0.5 +
        (body_temp > 100.4) * 0.4 +
        (heart_rate > 100) * 0.2 +
        np.random.normal(0, 0.2, n_samples)
    )
    
    # Create imbalanced distribution
    risk_level = []
    for score in risk_scores:
        rand = np.random.random()
        if rand < 0.268:  # 26.8% high risk
            risk_level.append('High Risk')
        elif rand < 0.599:  # 33.1% medium risk
            risk_level.append('Medium Risk')
        else:  # 40% low risk
            risk_level.append('Low Risk')
    
    # Create DataFrame
    data = pd.DataFrame({
        'Age': age.round(0).astype(int),
        'SystolicBP': systolic_bp.round(0).astype(int),
        'DiastolicBP': diastolic_bp.round(0).astype(int),
        'BS': blood_sugar.round(2),
        'BodyTemp': body_temp.round(1),
        'HeartRate': heart_rate.round(0).astype(int),
        'RiskLevel': risk_level
    })
    
    return data

def main():
    """Main function to demonstrate enhanced maternal health prediction"""
    print("Enhanced Maternal Health Risk Prediction (Thakkar et al.)")
    print("=" * 60)
    
    # Generate dataset
    print("Generating enhanced maternal health dataset...")
    data = generate_enhanced_maternal_dataset(1014)
    data.to_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/enhanced_maternal_health_dataset.csv', index=False)
    
    print(f"Dataset shape: {data.shape}")
    print(f"Risk level distribution:")
    print(data['RiskLevel'].value_counts())
    print(f"Risk level percentages:")
    print(data['RiskLevel'].value_counts(normalize=True) * 100)
    
    # Initialize predictor
    predictor = EnhancedMaternalHealthPredictor()
    
    # Preprocess data
    X, y = predictor.preprocess_data(data)
    
    # Train model
    X_test, y_test, y_pred, metrics = predictor.train_model(X, y)
    
    # Save model
    predictor.save_model('/Users/jayadevjigajinni/Desktop/Rakshu_Project/enhanced_maternal_health_model.pkl')
    
    # Test prediction
    sample_patient = {
        'Age': 32,
        'SystolicBP': 145,
        'DiastolicBP': 95,  # Will be removed during preprocessing
        'BS': 8.5,
        'BodyTemp': 99.2,
        'HeartRate': 85
    }
    
    result = predictor.predict(sample_patient)
    print(f"\nSample Prediction:")
    print(f"Patient Data: {sample_patient}")
    print(f"Predicted Risk: {result['predicted_risk']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print(f"Model: {result['model_type']}")
    print(f"All Probabilities: {result['probabilities']}")

if __name__ == "__main__":
    main()