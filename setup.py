from setuptools import setup, find_packages

setup(
    name="maternal-health-predictor",
    version="1.0.0",
    description="Comprehensive Maternal Health Assessment System",
    author="Research Team",
    author_email="research@maternalhealth.ai",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "streamlit>=1.20.0",
        "plotly>=5.0.0",
        "joblib>=1.0.0",
        "catboost>=1.0.0",
        "imbalanced-learn>=0.8.0",
        "shap>=0.40.0"
    ],
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
    ],
)