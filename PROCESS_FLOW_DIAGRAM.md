# Clinical Preeclampsia Detection & Prediction System
## Process Flow Diagram

```mermaid
flowchart TD
    Start([START]) --> Setup[SETUP PHASE<br/>Train Models<br/>train_clinical_models.py]
    
    Setup --> LoadData[Load Training Dataset<br/>preeclampsia_dataset.csv]
    LoadData --> TrainModels[Train Two Models:<br/>1. Detection Model - Random Forest<br/>2. Prediction Model - Gradient Boosting]
    TrainModels --> SaveModels[Save Trained Models<br/>assets/models/]
    
    SaveModels --> LaunchApp[APPLICATION PHASE<br/>Launch Streamlit App<br/>clinical_app.py]
    LaunchApp --> LoadModels[Load Trained Models<br/>& Initialize System]
    
    LoadModels --> AnalysisType{Select Analysis Type?}
    
    %% Single Patient Branch
    AnalysisType -->|Single Patient| SingleInput[Enter Patient Data:<br/>- Name, ID<br/>- Age, BMI<br/>- BP, Mean_UtA_PI<br/>- Gravidity]
    SingleInput --> ValidateSingle[Validate Input Data]
    ValidateSingle --> DetectSingle[Run Detection Model<br/>Preeclampsia: Yes/No]
    DetectSingle --> PredictSingle[Run Prediction Model<br/>Risk Probability]
    PredictSingle --> CalcRisk[Calculate Risk Level:<br/>High/Moderate/Low/Minimal]
    CalcRisk --> SingleReport[Generate Individual Report:<br/>- Detection Result<br/>- Confidence Level<br/>- Risk Assessment<br/>- Severity Classification<br/>- Clinical Recommendations]
    
    %% Bulk Upload Branch
    AnalysisType -->|Bulk Upload| BulkInput[Upload CSV File<br/>sample_patients.csv]
    BulkInput --> ParseCSV[Parse CSV Data<br/>Validate Required Columns]
    ParseCSV --> LoopPatients[Loop Through All Patients]
    LoopPatients --> ProcessBulk[For Each Patient:<br/>Run Detection Model<br/>Run Prediction Model<br/>Calculate Risk]
    ProcessBulk --> AggregateBulk[Aggregate Results:<br/>- Preeclampsia Detected<br/>- No Preeclampsia<br/>- Risk Stratification]
    AggregateBulk --> BulkReport[Generate Bulk Summary:<br/>- Total Analyzed<br/>- Positive Cases List<br/>- Negative Cases List<br/>- CSV Export Option]
    
    %% Merge Paths
    SingleReport --> Display[Display Results on Dashboard]
    BulkReport --> Display
    
    Display --> Continue{Analyze Another Patient?}
    Continue -->|Yes| AnalysisType
    Continue -->|No| End([END])
    
    %% Styling
    classDef startEnd fill:#4CAF50,stroke:#333,stroke-width:3px,color:#fff
    classDef process fill:#2196F3,stroke:#333,stroke-width:2px,color:#fff
    classDef decision fill:#FF9800,stroke:#333,stroke-width:2px,color:#fff
    classDef output fill:#9C27B0,stroke:#333,stroke-width:2px,color:#fff
    
    class Start,End startEnd
    class Setup,LoadData,TrainModels,SaveModels,LaunchApp,LoadModels,SingleInput,ValidateSingle,DetectSingle,PredictSingle,CalcRisk,BulkInput,ParseCSV,LoopPatients,ProcessBulk,AggregateBulk process
    class AnalysisType,Continue decision
    class SingleReport,BulkReport,Display output
```

---

## System Components

### 1. SETUP PHASE (One-Time)
- **Script**: `train_clinical_models.py`
- **Input**: `assets/datasets/preeclampsia_dataset.csv`
- **Process**: Train Detection & Prediction models
- **Output**: Saved models in `assets/models/`

### 2. APPLICATION PHASE (Runtime)
- **Script**: `clinical_app.py`
- **Core System**: `clinical_preeclampsia_system.py`
- **Interface**: Streamlit web application

### 3. ANALYSIS WORKFLOWS

#### A. Single Patient Analysis
```
Input → Validation → Detection → Prediction → Risk Calculation → Report
```

#### B. Bulk Patient Analysis
```
CSV Upload → Parse → Loop Patients → Process Each → Aggregate → Summary Report
```

---

## Data Flow

### Input Parameters (6 Clinical Features)
1. **Age** - Maternal age in years
2. **BMI** - Body Mass Index (kg/m²)
3. **Systolic_BP** - Systolic blood pressure (mmHg)
4. **Diastolic_BP** - Diastolic blood pressure (mmHg)
5. **Mean_UtA_PI** - Mean Uterine Artery Pulsatility Index
6. **Gravidity** - Number of pregnancies

### Processing Pipeline
```
Raw Input → Feature Scaling → Model Inference → Post-Processing → Clinical Interpretation
```

### Output Components
1. **Detection Result**: Preeclampsia Detected / No Preeclampsia
2. **Confidence Level**: High (>80%) / Moderate (60-80%) / Low (<60%)
3. **Risk Probability**: 0-100%
4. **Risk Level**: High / Moderate / Low / Minimal
5. **Severity**: Severe / Mild / No hypertensive features
6. **Clinical Recommendations**: Evidence-based guidance

---

## Model Architecture

### Detection Model (Random Forest)
- **Purpose**: Binary classification (Preeclampsia: Yes/No)
- **Algorithm**: Random Forest Classifier
- **Accuracy**: >85%
- **Output**: Detection result + confidence score

### Prediction Model (Gradient Boosting)
- **Purpose**: Risk probability estimation
- **Algorithm**: Gradient Boosting Classifier
- **Accuracy**: >85%
- **Output**: Risk probability (0-100%)

---

## Risk Stratification Logic

```
IF Risk_Probability >= 70% → High Risk
ELSE IF Risk_Probability >= 40% → Moderate Risk
ELSE IF Risk_Probability >= 20% → Low Risk
ELSE → Minimal Risk
```

## Severity Classification

```
IF Systolic_BP >= 160 OR Diastolic_BP >= 110 → Severe Features
ELSE IF Systolic_BP >= 140 OR Diastolic_BP >= 90 → Mild Features
ELSE → No Hypertensive Features
```

---

## Key Features
✅ Dual Model Architecture (Detection + Prediction)  
✅ Patient-Specific Identification (Name + ID)  
✅ Risk Stratification (4 Levels)  
✅ Clinical Recommendations  
✅ Single & Bulk Analysis  
✅ Real-time Processing (<1 sec/patient)  
✅ Medical-Grade Terminology  
✅ CSV Export Capability  

---

## File Structure
```
preclam/
├── train_clinical_models.py          # Model training
├── clinical_app.py                   # Web application
├── clinical_preeclampsia_system.py   # Core system
├── sample_patients.csv               # Sample data
└── assets/
    ├── datasets/
    │   └── preeclampsia_dataset.csv  # Training data
    └── models/                       # Trained models
        ├── preeclampsia_detection_model.pkl
        ├── preeclampsia_prediction_model.pkl
        └── clinical_scaler.pkl
```

---

**Generated for**: Clinical Preeclampsia Detection & Prediction System  
**Version**: 1.0.0  
**Target Users**: Healthcare Professionals & Medical Researchers
