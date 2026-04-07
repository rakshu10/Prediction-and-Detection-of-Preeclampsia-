#!/usr/bin/env python3
"""
Main script to run the complete Preeclampsia Detection Project
"""

import os
import sys
import subprocess

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True

def generate_dataset():
    """Generate the preeclampsia dataset"""
    print("\n📊 Generating preeclampsia dataset...")
    try:
        from data_generator import generate_preeclampsia_dataset
        dataset = generate_preeclampsia_dataset(1000)
        dataset.to_csv('preeclampsia_dataset.csv', index=False)
        print("✅ Dataset generated successfully!")
        print(f"   - Total samples: {len(dataset)}")
        print(f"   - Preeclampsia cases: {dataset['Preeclampsia'].sum()}")
        print(f"   - Normal cases: {len(dataset) - dataset['Preeclampsia'].sum()}")
    except Exception as e:
        print(f"❌ Error generating dataset: {e}")
        return False
    return True

def train_clinical_model():
    """Train the clinical prediction model"""
    print("\n🤖 Training clinical prediction model...")
    try:
        from preeclampsia_model import main as train_model
        train_model()
        print("✅ Clinical model trained successfully!")
    except Exception as e:
        print(f"❌ Error training clinical model: {e}")
        return False
    return True

def test_image_processing():
    """Test the image processing module"""
    print("\n🔬 Testing ultrasound image processing...")
    try:
        from image_processing import main as test_images
        test_images()
        print("✅ Image processing tested successfully!")
    except Exception as e:
        print(f"❌ Error in image processing: {e}")
        return False
    return True

def train_maternal_health_model():
    """Train the maternal health risk model"""
    print("\n🤱 Training maternal health risk model...")
    try:
        from maternal_health_predictor import main as train_maternal
        train_maternal()
        print("✅ Basic maternal health model trained successfully!")
    except Exception as e:
        print(f"❌ Error training basic maternal health model: {e}")
        return False
    return True

def train_enhanced_maternal_health_model():
    """Train the enhanced maternal health risk model"""
    print("\n🎯 Training enhanced maternal health risk model...")
    try:
        from enhanced_maternal_health import main as train_enhanced
        train_enhanced()
        print("✅ Enhanced maternal health model trained successfully!")
    except Exception as e:
        print(f"❌ Error training enhanced maternal health model: {e}")
        return False
    return True

def train_advanced_preeclampsia_model():
    """Train the advanced preeclampsia prediction model"""
    print("\n🔬 Training advanced preeclampsia prediction model...")
    try:
        from advanced_preeclampsia_predictor import main as train_advanced
        train_advanced()
        print("✅ Advanced preeclampsia model trained successfully!")
    except Exception as e:
        print(f"❌ Error training advanced preeclampsia model: {e}")
        return False
    return True

def launch_web_app():
    """Launch the Streamlit web application"""
    print("\n🌐 Launching web application...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
    except KeyboardInterrupt:
        print("\n👋 Web application closed by user")
    except Exception as e:
        print(f"❌ Error launching web app: {e}")

def main():
    """Main function to run the complete project"""
    print("🏥 Preeclampsia Detection System - Project Setup")
    print("=" * 50)
    
    # Change to project directory
    project_dir = "/Users/jayadevjigajinni/Desktop/Rakshu_Project"
    os.chdir(project_dir)
    print(f"📁 Working directory: {project_dir}")
    
    # Step 1: Install requirements
    if not install_requirements():
        print("❌ Failed to install requirements. Exiting.")
        return
    
    # Step 2: Generate dataset
    if not generate_dataset():
        print("❌ Failed to generate dataset. Exiting.")
        return
    
    # Step 3: Train clinical model
    if not train_clinical_model():
        print("❌ Failed to train clinical model. Exiting.")
        return
    
    # Step 4: Test image processing
    if not test_image_processing():
        print("❌ Failed to test image processing. Continuing anyway...")
    
    # Step 5: Train maternal health models
    if not train_maternal_health_model():
        print("❌ Failed to train basic maternal health model. Continuing anyway...")
    
    if not train_enhanced_maternal_health_model():
        print("❌ Failed to train enhanced maternal health model. Continuing anyway...")
    
    if not train_advanced_preeclampsia_model():
        print("❌ Failed to train advanced preeclampsia model. Continuing anyway...")
    
    # Step 7: Launch web application
    print("\n🎉 Setup completed successfully!")
    print("\nYou can now:")
    print("1. Run 'streamlit run streamlit_app.py' to launch the web interface")
    print("2. Use the trained models for predictions")
    print("3. Analyze clinical data and ultrasound images")
    
    # Ask user if they want to launch the web app
    launch = input("\nWould you like to launch the web application now? (y/n): ")
    if launch.lower() in ['y', 'yes']:
        launch_web_app()
    else:
        print("👍 You can launch it later using: streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()