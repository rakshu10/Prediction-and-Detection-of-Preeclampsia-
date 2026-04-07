#!/bin/bash
echo "🏥 Maternal Health Prediction System"
echo "===================================="
echo ""
echo "Step 1: Installing dependencies..."
pip install -q -r requirements.txt
echo "✓ Dependencies installed"
echo ""
echo "Step 2: Training models..."
python3 main.py --train
echo ""
echo "Step 3: Launching web application..."
python3 -m streamlit run streamlit_app.py
