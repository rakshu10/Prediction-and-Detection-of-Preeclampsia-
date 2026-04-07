"""
Train Clinical Preeclampsia Detection and Prediction Models
"""

from clinical_preeclampsia_system import ClinicalPreeclampsiaSystem
import pandas as pd

def main():
    print("="*80)
    print("CLINICAL PREECLAMPSIA DETECTION SYSTEM - MODEL TRAINING")
    print("="*80)
    
    # Initialize system
    system = ClinicalPreeclampsiaSystem()
    
    # Train models
    print("\nTraining detection and prediction models...")
    detection_acc, prediction_acc = system.train_models()
    
    # Save models
    print("\nSaving trained models...")
    system.save_models()
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"Detection Model Accuracy: {detection_acc:.2%}")
    print(f"Prediction Model Accuracy: {prediction_acc:.2%}")
    print("\nModels saved to: assets/models/")
    print("\nYou can now run the clinical application:")
    print("  streamlit run clinical_app.py")
    print("="*80)

if __name__ == "__main__":
    main()
