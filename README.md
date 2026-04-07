# 🏥 Clinical Preeclampsia Detection & Prediction System

A medical-grade system for preeclampsia detection and risk prediction, designed for healthcare professionals and medical researchers.

## ⚠️ IMPORTANT: New Clinical System

**This project has been completely restructured** to provide a focused, medical-grade preeclampsia detection and prediction system.

### 🎯 What This System Does

- ✅ **Detects Preeclampsia**: Identifies whether patients have preeclampsia
- ✅ **Predicts Risk**: Assesses risk levels (High/Moderate/Low/Minimal)
- ✅ **Patient Identification**: Shows results with patient names and IDs
- ✅ **Single & Bulk Analysis**: Analyze one patient or upload multiple patients
- ✅ **Medical Terminology**: Uses proper clinical language for healthcare professionals
- ✅ **Clinical Recommendations**: Provides evidence-based guidance

## 🚀 Quick Start (3 Steps)

### Step 1: Train Models
```bash
python train_clinical_models.py
```

### Step 2: Launch Application
```bash
streamlit run clinical_app.py
```

### Step 3: Analyze Patients
- **Single Patient**: Enter patient data manually
- **Bulk Upload**: Upload CSV file with multiple patients

## 📚 Documentation

- **[QUICKSTART.md](QUICKSTART.md)** - Get started in 3 steps
- **[README_CLINICAL.md](README_CLINICAL.md)** - Complete clinical documentation
- **[SYSTEM_OVERVIEW.md](SYSTEM_OVERVIEW.md)** - Detailed system overview
- **[sample_patients.csv](sample_patients.csv)** - Example patient data

## 📊 Example Results

### Single Patient Assessment
```
⚠️ PREECLAMPSIA DETECTED

Patient: Jennifer Wilson (ID: MRN006)
Diagnosis: Preeclampsia - High Confidence
Detection Confidence: 92.3%
Risk Level: High Risk
Severity: Severe Preeclampsia Features

Clinical Recommendations:
1. Immediate obstetric consultation required
2. Monitor blood pressure every 4 hours
3. Laboratory workup: CBC, LFT, RFT, Uric Acid
4. Consider hospitalization
```

### Bulk Analysis Summary
```
Total Patients Analyzed: 10
Preeclampsia Detected: 3 patients
No Preeclampsia: 7 patients

Patients WITH Preeclampsia:
- Jennifer Wilson (MRN006) - High Risk
- Amanda Davis (MRN004) - High Risk  
- Betty Thomas (MRN010) - Moderate Risk

Patients WITHOUT Preeclampsia:
- Sarah Johnson (MRN001) - Low Risk
- Emily Williams (MRN002) - Moderate Risk
- [... 5 more patients ...]
```

## 📝 CSV Format for Bulk Upload

```csv
Patient_Name,Patient_ID,Age,BMI,Systolic_BP,Diastolic_BP,Mean_UtA_PI,Gravidity
Sarah Johnson,MRN001,28,24.5,120,78,1.1,1
Emily Williams,MRN002,32,28.3,145,92,1.6,2
```

**Required Columns:**
- `Patient_Name` - Full patient name
- `Patient_ID` - Medical record number (optional)
- `Age` - Age in years
- `BMI` - Body Mass Index (kg/m²)
- `Systolic_BP` - Systolic blood pressure (mmHg)
- `Diastolic_BP` - Diastolic blood pressure (mmHg)
- `Mean_UtA_PI` - Mean Uterine Artery Pulsatility Index
- `Gravidity` - Number of pregnancies

## 🔬 Clinical Features

### Detection Capabilities
- **Preeclampsia Detection**: Binary classification (Yes/No)
- **Confidence Levels**: High (>80%), Moderate (60-80%), Low (<60%)
- **Risk Stratification**: High/Moderate/Low/Minimal Risk
- **Severity Assessment**: Severe/Mild/No hypertensive features

### Clinical Parameters
- Maternal Age
- Body Mass Index (BMI)
- Systolic Blood Pressure
- Diastolic Blood Pressure  
- Mean Uterine Artery Pulsatility Index
- Gravidity (number of pregnancies)

### Risk Levels
| Risk Level | Probability | Clinical Action |
|------------|-------------|------------------|
| High Risk | ≥70% | Immediate intervention |
| Moderate Risk | 40-70% | Enhanced monitoring |
| Low Risk | 20-40% | Regular monitoring |
| Minimal Risk | <20% | Routine care |

## ⚠️ Clinical Disclaimer

**IMPORTANT MEDICAL NOTICE:**

This system is a **clinical decision support tool** for healthcare professionals. It should be used in conjunction with:

- Comprehensive clinical assessment
- Physical examination findings
- Laboratory test results
- Institutional protocols and guidelines
- Professional medical judgment

**This system is NOT:**
- A replacement for clinical judgment
- A standalone diagnostic tool
- Suitable for patient self-diagnosis
- A substitute for professional medical advice

## 🛠️ Technical Details

### Models
- **Detection Model**: Random Forest Classifier (>85% accuracy)
- **Prediction Model**: Gradient Boosting Classifier (>85% accuracy)
- **Features**: 6 clinical parameters
- **Training Data**: Clinical preeclampsia dataset

### Performance
- Detection Accuracy: >85%
- Prediction Accuracy: >85%
- Processing Speed: <1 second per patient
- Bulk Analysis: Handles 100+ patients efficiently

## 💾 Installation

```bash
# Clone repository
git clone <repository-url>
cd prototype

# Install dependencies
pip install -r requirements.txt

# Train models (one-time setup)
python train_clinical_models.py

# Launch application
streamlit run clinical_app.py
```

## 📁 Project Structure

```
prototype/
├── clinical_preeclampsia_system.py   # Core detection & prediction system
├── clinical_app.py                   # Streamlit web application
├── train_clinical_models.py          # Model training script
├── sample_patients.csv               # Sample patient data
├── assets/
│   ├── datasets/
│   │   └── preeclampsia_dataset.csv  # Training data
│   └── models/                       # Trained models (generated)
├── README.md                         # This file
├── README_CLINICAL.md                # Complete clinical documentation
├── QUICKSTART.md                     # Quick start guide
└── SYSTEM_OVERVIEW.md                # Detailed system overview
```

## 👥 Target Users

- Obstetricians
- Maternal-Fetal Medicine Specialists
- Midwives
- Prenatal Care Providers
- Medical Researchers
- Clinical Research Teams

## 🎯 Key Features

### ✅ What Makes This System Different

1. **Both Detection AND Prediction**
   - Detects current preeclampsia
   - Predicts future risk
   - Combined assessment for comprehensive care

2. **Patient-Specific Results**
   - Every result shows patient name
   - Patient ID/Medical record number included
   - Clear identification in bulk analysis

3. **Medical-Grade Terminology**
   - Clinical diagnosis categories
   - Evidence-based risk stratification
   - Severity assessment using BP criteria
   - Professional medical language

4. **Comprehensive Reporting**
   - Individual patient reports
   - Bulk analysis summaries
   - Separate lists for positive/negative cases
   - Downloadable CSV reports

5. **Clinical Recommendations**
   - Evidence-based guidance
   - Monitoring frequency
   - Laboratory tests needed
   - Follow-up schedules

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Detection Accuracy | >85% |
| Prediction Accuracy | >85% |
| Processing Speed | <1 sec/patient |
| Bulk Capacity | 100+ patients |
| Report Generation | Instant |

## 🔍 Troubleshooting

### Models not found?
```bash
python train_clinical_models.py
```

### CSV upload error?
- Check all required columns are present
- Verify column names match exactly
- Ensure no empty cells in required columns

### Application won't start?
```bash
pip install streamlit pandas numpy scikit-learn plotly joblib
streamlit run clinical_app.py
```

## 📞 Support

For questions or issues:
1. Check `QUICKSTART.md` for setup help
2. Review `README_CLINICAL.md` for detailed documentation  
3. See "System Information" page in the application
4. Verify clinical parameters are within valid ranges

## 📝 Version History

**Version 1.0.0** (Current)
- Complete system restructure
- Medical-grade interface
- Single patient assessment
- Bulk patient analysis
- Clinical detection and prediction
- Risk stratification
- Patient-specific reporting
- Evidence-based recommendations

## 🎓 Clinical Background

Preeclampsia is a serious pregnancy complication:
- Affects 5-8% of pregnancies worldwide
- Characterized by new-onset hypertension (BP ≥140/90 mmHg)
- Occurs after 20 weeks of gestation
- Leading cause of maternal and perinatal morbidity/mortality
- Early detection crucial for timely intervention

## 🚀 Get Started Now

```bash
# 1. Train models (one-time, ~2 minutes)
python train_clinical_models.py

# 2. Launch application
streamlit run clinical_app.py

# 3. Open browser to http://localhost:8501
# 4. Start analyzing patients!
```

---

**Developed for Healthcare Professionals and Medical Researchers**

*For research and clinical decision support purposes*
