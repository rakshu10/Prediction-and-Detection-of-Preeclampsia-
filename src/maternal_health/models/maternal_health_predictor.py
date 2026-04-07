import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

# XGBoost disabled due to library compatibility issues
XGBClassifier = None

class MaternalHealthPredictor:
    """
    Maternal Health Risk Predictor based on Assaduzzaman et al. research
    Uses ensemble methods for multi-class risk classification (Low/Medium/High)
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.best_model = None
        self.best_model_name = None
        
    def preprocess_data(self, data):
        """Preprocess maternal health dataset"""
        df = data.copy()
        
        # Handle categorical variables if any
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'RiskLevel':  # Don't encode target variable yet
                df[col] = self.label_encoder.fit_transform(df[col])
        
        # Select features (excluding target)
        feature_columns = [col for col in df.columns if col != 'RiskLevel']
        X = df[feature_columns]
        
        # Encode target variable
        y = self.label_encoder.fit_transform(df['RiskLevel'])
        
        self.feature_names = feature_columns
        return X, y
    
    def train_models(self, X, y):
        """Train multiple ML models and compare performance"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42)
        }
        
        # Add CatBoost if available
        if CatBoostClassifier:
            models['CatBoost'] = CatBoostClassifier(verbose=False, random_state=42)
        # Note: XGBoost disabled due to library issues on this system
        
        results = {}
        best_f1 = 0
        
        print("Training and evaluating models...")
        print("=" * 50)
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train_scaled, y_train)
            
            # Predictions
            y_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred
            }
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            
            # Track best model
            if f1 > best_f1:
                best_f1 = f1
                self.best_model = model
                self.best_model_name = name
        
        self.models = results
        
        # Plot comparison
        self.plot_model_comparison()
        
        # Plot confusion matrix for best model
        self.plot_confusion_matrix(y_test, results[self.best_model_name]['predictions'])
        
        # Feature importance for Random Forest
        if 'Random Forest' in results:
            self.plot_feature_importance(results['Random Forest']['model'])
        
        print(f"\nBest Model: {self.best_model_name} (F1-Score: {best_f1:.4f})")
        
        return X_test_scaled, y_test, results
    
    def plot_model_comparison(self):
        """Plot model performance comparison"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        model_names = list(self.models.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, metric in enumerate(metrics):
            values = [self.models[name][metric] for name in model_names]
            
            bars = axes[i].bar(model_names, values, alpha=0.8)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/maternal_health_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        risk_levels = self.label_encoder.classes_
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=risk_levels, yticklabels=risk_levels)
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.ylabel('Actual Risk Level')
        plt.xlabel('Predicted Risk Level')
        plt.tight_layout()
        plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/maternal_health_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, rf_model):
        """Plot feature importance from Random Forest"""
        if hasattr(rf_model, 'feature_importances_'):
            importances = rf_model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            plt.figure(figsize=(10, 6))
            plt.title('Feature Importance (Random Forest)')
            plt.bar(range(len(importances)), importances[indices])
            plt.xticks(range(len(importances)), [self.feature_names[i] for i in indices], rotation=45)
            plt.ylabel('Importance Score')
            plt.tight_layout()
            plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/maternal_health_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def predict(self, patient_data):
        """Make prediction for new patient data"""
        if self.best_model is None:
            raise ValueError("Model not trained yet!")
        
        # Ensure patient_data is in correct format
        if isinstance(patient_data, dict):
            patient_df = pd.DataFrame([patient_data])
        else:
            patient_df = patient_data.copy()
        
        # Handle missing enhanced features with defaults
        enhanced_defaults = {
            'Hemoglobin': 12.5,
            'WeightGain': 12.0,
            'GestationalAge': 28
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
        
        # Make prediction
        prediction = self.best_model.predict(X_patient_scaled)[0]
        probabilities = self.best_model.predict_proba(X_patient_scaled)[0]
        
        # Get risk level names
        risk_levels = self.label_encoder.classes_
        predicted_risk = risk_levels[prediction]
        
        # Create probability dictionary
        prob_dict = {risk_levels[i]: prob for i, prob in enumerate(probabilities)}
        
        return {
            'predicted_risk': predicted_risk,
            'probabilities': prob_dict,
            'confidence': max(probabilities),
            'model_used': self.best_model_name
        }
    
    def save_model(self, filepath):
        """Save trained model"""
        model_data = {
            'best_model': self.best_model,
            'best_model_name': self.best_model_name,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'models': {name: result['model'] for name, result in self.models.items()}
        }
        joblib.dump(model_data, filepath)
        print(f"Maternal health model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        model_data = joblib.load(filepath)
        self.best_model = model_data['best_model']
        self.best_model_name = model_data['best_model_name']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        print(f"Maternal health model loaded from {filepath}")

def generate_maternal_health_dataset(n_samples=1000):
    """Generate synthetic maternal health dataset based on Assaduzzaman et al. paper"""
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
    
    # Heart rate (normal range 60-100 bpm)
    heart_rate = np.random.normal(80, 15, n_samples)
    heart_rate = np.clip(heart_rate, 60, 120)
    
    # Create risk levels based on multiple factors
    risk_scores = (
        (age > 35) * 0.3 +
        (age < 18) * 0.4 +
        (systolic_bp > 140) * 0.4 +
        (diastolic_bp > 90) * 0.3 +
        (blood_sugar > 7.0) * 0.5 +  # Diabetes threshold
        (blood_sugar < 3.5) * 0.3 +  # Hypoglycemia
        (body_temp > 100.4) * 0.4 +  # Fever
        (heart_rate > 100) * 0.2 +
        np.random.normal(0, 0.2, n_samples)
    )
    
    # Classify into risk levels
    risk_level = np.where(risk_scores > 0.8, 'High Risk',
                         np.where(risk_scores > 0.4, 'Medium Risk', 'Low Risk'))
    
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
    """Main function to demonstrate maternal health prediction"""
    # Generate dataset
    print("Generating maternal health dataset...")
    data = generate_maternal_health_dataset(1000)
    data.to_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/maternal_health_dataset.csv', index=False)
    
    print(f"Dataset shape: {data.shape}")
    print(f"Risk level distribution:")
    print(data['RiskLevel'].value_counts())
    
    # Initialize predictor
    predictor = MaternalHealthPredictor()
    
    # Preprocess data
    X, y = predictor.preprocess_data(data)
    
    # Train models
    X_test, y_test, results = predictor.train_models(X, y)
    
    # Save model
    predictor.save_model('/Users/jayadevjigajinni/Desktop/Rakshu_Project/maternal_health_model.pkl')
    
    # Test prediction
    sample_patient = {
        'Age': 32,
        'SystolicBP': 145,
        'DiastolicBP': 95,
        'BS': 8.5,  # High blood sugar
        'BodyTemp': 99.2,
        'HeartRate': 85
    }
    
    result = predictor.predict(sample_patient)
    print(f"\nSample Prediction:")
    print(f"Patient Data: {sample_patient}")
    print(f"Predicted Risk: {result['predicted_risk']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print(f"All Probabilities: {result['probabilities']}")

if __name__ == "__main__":
    main()