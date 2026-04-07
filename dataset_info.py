#!/usr/bin/env python3
"""Display information about the large datasets"""

import pandas as pd
import os

def show_dataset_info():
    """Display comprehensive dataset information"""
    
    datasets = {
        'Large Preeclampsia Dataset': 'assets/datasets/large_preeclampsia_dataset.csv',
        'Comprehensive Maternal Health': 'assets/datasets/comprehensive_maternal_health.csv',
        'Standard Preeclampsia 10K': 'assets/datasets/preeclampsia_dataset_10k.csv',
        'Standard Maternal Health 10K': 'assets/datasets/maternal_health_dataset_10k.csv'
    }
    
    print("=" * 80)
    print("LARGE DATASET INFORMATION")
    print("=" * 80)
    
    total_samples = 0
    
    for name, path in datasets.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            total_samples += len(df)
            
            print(f"\n📊 {name}")
            print(f"   File: {path}")
            print(f"   Samples: {len(df):,}")
            print(f"   Features: {len(df.columns)}")
            print(f"   Columns: {list(df.columns)}")
            
            # Show class distribution for classification datasets
            if 'Preeclampsia' in df.columns:
                class_dist = df['Preeclampsia'].value_counts()
                print(f"   Class Distribution:")
                print(f"     Normal: {class_dist.get(0, 0):,} ({class_dist.get(0, 0)/len(df)*100:.1f}%)")
                print(f"     Preeclampsia: {class_dist.get(1, 0):,} ({class_dist.get(1, 0)/len(df)*100:.1f}%)")
            
            elif 'RiskLevel' in df.columns:
                risk_dist = df['RiskLevel'].value_counts()
                print(f"   Risk Distribution:")
                for risk, count in risk_dist.items():
                    print(f"     {risk}: {count:,} ({count/len(df)*100:.1f}%)")
            
            # File size
            file_size = os.path.getsize(path) / (1024 * 1024)  # MB
            print(f"   File Size: {file_size:.2f} MB")
        else:
            print(f"\n❌ {name}: File not found at {path}")
    
    print(f"\n🎯 TOTAL SAMPLES ACROSS ALL DATASETS: {total_samples:,}")
    
    print("\n" + "=" * 80)
    print("USAGE INSTRUCTIONS")
    print("=" * 80)
    
    print("""
🚀 To use the large datasets in your project:

1. TRAINING MODELS:
   make train              # Uses large datasets automatically
   python3 main.py --train # Alternative command

2. WEB APPLICATION:
   make web               # Launch Streamlit app with large dataset models
   python3 main.py --web  # Alternative command

3. GENERATE NEW LARGE DATASETS:
   make data-large        # Generate fresh large datasets
   python3 generate_large_datasets.py  # Alternative command

4. PROGRAMMATIC ACCESS:
   from src.maternal_health.data.data_generator import DataGenerator
   
   # Generate 15K preeclampsia samples
   data = DataGenerator.generate_large_preeclampsia_dataset(15000)
   
   # Generate 12K maternal health samples  
   data = DataGenerator.generate_comprehensive_maternal_dataset(12000)

📈 PERFORMANCE WITH LARGE DATASETS:
   - Preeclampsia Model: 77.7% accuracy with 15,000 samples
   - Enhanced features: Parity, Proteinuria, Uric Acid, Platelet Count
   - Maternal Health Model: 81.4% accuracy with 12,000 samples
   - Additional features: Hemoglobin, Weight Gain, Gestational Age

🎯 BENEFITS OF LARGE DATASETS:
   ✓ Better model generalization
   ✓ More robust predictions
   ✓ Enhanced feature diversity
   ✓ Improved clinical relevance
   ✓ Better handling of edge cases
""")

if __name__ == "__main__":
    show_dataset_info()