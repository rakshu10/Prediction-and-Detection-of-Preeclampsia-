#!/usr/bin/env python3
"""Generate large datasets for maternal health prediction"""

import os
from src.maternal_health.data.data_generator import DataGenerator

def main():
    """Generate and save large datasets"""
    
    # Create assets/datasets directory if it doesn't exist
    os.makedirs('assets/datasets', exist_ok=True)
    
    print("Generating large datasets...")
    
    # Generate large preeclampsia dataset (15,000 samples)
    print("Creating large preeclampsia dataset (15,000 samples)...")
    large_preeclampsia = DataGenerator.generate_large_preeclampsia_dataset(15000)
    large_preeclampsia.to_csv('assets/datasets/large_preeclampsia_dataset.csv', index=False)
    print(f"✓ Saved: large_preeclampsia_dataset.csv ({len(large_preeclampsia)} samples)")
    
    # Generate comprehensive maternal health dataset (12,000 samples)
    print("Creating comprehensive maternal health dataset (12,000 samples)...")
    comprehensive_maternal = DataGenerator.generate_comprehensive_maternal_dataset(12000)
    comprehensive_maternal.to_csv('assets/datasets/comprehensive_maternal_health.csv', index=False)
    print(f"✓ Saved: comprehensive_maternal_health.csv ({len(comprehensive_maternal)} samples)")
    
    # Generate updated standard datasets with 10,000 samples
    print("Creating updated standard datasets (10,000 samples each)...")
    
    preeclampsia_10k = DataGenerator.generate_preeclampsia_dataset(10000)
    preeclampsia_10k.to_csv('assets/datasets/preeclampsia_dataset_10k.csv', index=False)
    print(f"✓ Saved: preeclampsia_dataset_10k.csv ({len(preeclampsia_10k)} samples)")
    
    maternal_health_10k = DataGenerator.generate_maternal_health_dataset(10000)
    maternal_health_10k.to_csv('assets/datasets/maternal_health_dataset_10k.csv', index=False)
    print(f"✓ Saved: maternal_health_dataset_10k.csv ({len(maternal_health_10k)} samples)")
    
    print("\n📊 Dataset Summary:")
    print(f"- Large Preeclampsia: {len(large_preeclampsia):,} samples, {len(large_preeclampsia.columns)} features")
    print(f"- Comprehensive Maternal: {len(comprehensive_maternal):,} samples, {len(comprehensive_maternal.columns)} features")
    print(f"- Standard Preeclampsia 10K: {len(preeclampsia_10k):,} samples, {len(preeclampsia_10k.columns)} features")
    print(f"- Standard Maternal 10K: {len(maternal_health_10k):,} samples, {len(maternal_health_10k.columns)} features")
    
    print("\n✅ All large datasets generated successfully!")

if __name__ == "__main__":
    main()