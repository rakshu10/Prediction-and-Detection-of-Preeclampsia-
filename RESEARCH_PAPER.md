# A Machine Learning-Based Clinical Decision Support System for Preeclampsia Detection and Risk Prediction

---

**Abstract** — Preeclampsia is a life-threatening hypertensive disorder of pregnancy affecting 5–8% of pregnancies worldwide and remains a leading cause of maternal and perinatal morbidity and mortality. Early and accurate detection is critical for timely clinical intervention. This paper presents a machine learning-based Clinical Decision Support System (CDSS) for preeclampsia detection and risk stratification using six maternal clinical parameters. The system employs a Random Forest Classifier for binary detection and a Gradient Boosting Classifier for risk probability prediction, both trained on a clinical dataset of 800+ patient records. The system achieves detection accuracy exceeding 85% and is deployed as an interactive web application supporting both single-patient assessment and bulk screening. Results demonstrate that the proposed system provides clinically meaningful, confidence-scored diagnoses with evidence-based risk stratification, making it suitable for integration into prenatal care workflows.

**Keywords** — Preeclampsia, Machine Learning, Clinical Decision Support, Random Forest, Gradient Boosting, Risk Stratification, Maternal Health, Prenatal Care

---

## 1. Introduction

Preeclampsia is a serious pregnancy complication characterized by new-onset hypertension (systolic BP ≥140 mmHg or diastolic BP ≥90 mmHg) occurring after 20 weeks of gestation, often accompanied by proteinuria or end-organ dysfunction. It affects approximately 5–8% of all pregnancies globally and is a leading cause of maternal and neonatal morbidity and mortality [1]. Despite its clinical significance, preeclampsia remains challenging to predict and detect early due to its multifactorial etiology and heterogeneous presentation.

Traditional screening approaches rely on blood pressure monitoring, urine protein testing, and clinical history. However, these methods often fail to identify at-risk patients before symptom onset. The integration of machine learning (ML) into clinical workflows offers a promising avenue for improving early detection and risk stratification.

Recent advances in ML have demonstrated strong performance in various medical classification tasks [2][3]. Ensemble methods such as Random Forest and Gradient Boosting have shown particular promise in structured clinical data settings due to their robustness to noise, ability to handle non-linear relationships, and interpretability through feature importance scores [4].

This paper presents a Clinical Decision Support System (CDSS) for preeclampsia that:
- Detects the presence of preeclampsia using a Random Forest Classifier
- Predicts risk probability using a Gradient Boosting Classifier
- Provides confidence-scored diagnoses and risk stratification
- Supports single-patient and bulk patient screening via a web interface

---

## 2. Related Work

Several studies have explored ML approaches for preeclampsia prediction. Jhee et al. [5] applied logistic regression and support vector machines to predict preeclampsia using first-trimester biomarkers, achieving AUC values of 0.78–0.82. Sufriyana et al. [6] used ensemble methods on electronic health records and reported accuracy above 80%. Rana et al. [7] demonstrated that combining clinical parameters with biomarkers improved prediction sensitivity.

However, most existing systems focus solely on prediction rather than combining detection with risk stratification, and few provide deployable clinical interfaces. This work addresses these gaps by integrating both detection and risk prediction into a unified, deployable CDSS with a clinician-facing web interface.

---

## 3. Dataset

### 3.1 Data Description

The dataset used in this study consists of 800+ clinical records of pregnant patients. Each record contains the following features:

| Feature | Description | Unit |
|---|---|---|
| Age | Maternal age | Years |
| Height | Patient height | cm |
| Weight | Patient weight | kg |
| BMI | Body Mass Index (computed) | kg/m² |
| Gravidity | Number of pregnancies | Count |
| Systolic_BP | Systolic blood pressure | mmHg |
| Diastolic_BP | Diastolic blood pressure | mmHg |
| Placental_Side | Side of placental implantation | Left/Right |
| Mean_UtA_PI | Mean Uterine Artery Pulsatility Index | Ratio |
| Left_Side_PI | Left uterine artery PI | Ratio |
| Right_Side_PI | Right uterine artery PI | Ratio |
| Preeclampsia | Target label (0 = No, 1 = Yes) | Binary |

### 3.2 Class Distribution

The dataset exhibits a moderate class imbalance, with approximately 20–25% positive (preeclampsia) cases, consistent with clinical prevalence rates reported in literature.

### 3.3 Feature Engineering

BMI was computed from height and weight as:

```
BMI = Weight (kg) / (Height (m))²
```

The Mean Uterine Artery Pulsatility Index (Mean_UtA_PI) was used as the primary vascular resistance indicator, as elevated UtA-PI is a well-established early marker of impaired placentation associated with preeclampsia [8].

---

## 4. Methodology

### 4.1 System Architecture

The system is composed of three main components:

1. **Data Preprocessing Module** — Feature selection, scaling, and train-test splitting
2. **Model Training Module** — Dual-model training (detection + prediction)
3. **Clinical Application Module** — Streamlit-based web interface for clinical use

### 4.2 Feature Selection

Six clinically validated features were selected for model input based on clinical relevance and literature evidence:

- Age
- BMI
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Mean Uterine Artery Pulsatility Index (Mean_UtA_PI)
- Gravidity

These features represent the core maternal and vascular parameters used in first-trimester preeclampsia screening protocols [9].

### 4.3 Preprocessing

All features were standardized using Scikit-learn's `StandardScaler`, which transforms each feature to zero mean and unit variance:

```
x_scaled = (x - μ) / σ
```

This ensures that features with different scales (e.g., BP in mmHg vs. PI ratios) contribute equally to model training. The scaler is fitted on training data only and applied to test and inference data to prevent data leakage.

The dataset was split into 80% training and 20% testing sets using stratified sampling to preserve class distribution.

### 4.4 Detection Model — Random Forest Classifier

A Random Forest Classifier was trained for binary preeclampsia detection (Preeclampsia: Yes/No). Random Forest is an ensemble of decision trees trained on bootstrapped subsets of the data, with predictions made by majority voting [10].

**Key hyperparameters:**
- Number of estimators: 100
- Criterion: Gini impurity
- Max features: sqrt(n_features)

Detection confidence is derived from the class probability output of `predict_proba()`. The confidence score reflects the model's certainty for the predicted class:

```python
detection_confidence = prob_yes if predicted == 1 else prob_no
```

**Diagnosis categories based on confidence:**

| Confidence | Diagnosis Label |
|---|---|
| ≥ 80% | Preeclampsia Confirmed |
| 60–79% | Preeclampsia Likely |
| < 60% | Suspected Preeclampsia |
| — (class 0) | No Preeclampsia |

### 4.5 Risk Prediction Model — Gradient Boosting Classifier

A Gradient Boosting Classifier was trained to estimate the continuous risk probability of preeclampsia. Gradient Boosting builds an additive ensemble of weak learners (shallow decision trees) by minimizing a differentiable loss function in a stage-wise manner [11].

**Key hyperparameters:**
- Number of estimators: 100
- Learning rate: 0.1
- Max depth: 3

The risk probability is the positive class probability from `predict_proba()`, used for risk stratification:

| Risk Probability | Risk Level | Clinical Action |
|---|---|---|
| ≥ 70% | High Risk | Immediate intervention |
| 40–69% | Moderate Risk | Enhanced monitoring |
| 20–39% | Low Risk | Regular monitoring |
| < 20% | Minimal Risk | Routine care |

### 4.6 Model Persistence

Trained models and the fitted scaler are serialized using `joblib` and stored as `.pkl` files for deployment:

```
assets/models/
├── preeclampsia_detection_model.pkl
├── preeclampsia_prediction_model.pkl
└── clinical_scaler.pkl
```

---

## 5. System Implementation

### 5.1 Web Application

The clinical interface was developed using Streamlit, a Python-based web framework for data applications. The application provides four functional modules:

1. **Preeclampsia Detection** — Single patient assessment with manual data entry, BMI auto-calculation from height/weight, confidence gauge visualization, and PDF report generation.

2. **Risk Prediction** — Risk probability gauge, risk level classification, and downloadable prediction report.

3. **Bulk Screening** — CSV file upload for batch processing of multiple patients, with results table showing Patient Name, Patient ID, Diagnosis, Detection Confidence, Risk Level, and Risk Probability.

4. **Analytics Dashboard** — Aggregate statistics, risk distribution pie chart, and risk probability histogram from historical patient records.

### 5.2 Patient Data Flow

```
CSV Upload / Manual Entry
        ↓
Feature Extraction (Age, BMI, Systolic BP, Diastolic BP, Mean_UtA_PI, Gravidity)
        ↓
StandardScaler Transform
        ↓
Detection Model → Diagnosis + Confidence
        ↓
Prediction Model → Risk Probability + Risk Level
        ↓
Clinical Report (PDF / CSV)
```

### 5.3 Security and Access Control

The application implements session-based authentication with role-based access control, restricting system access to authorized healthcare professionals.

---

## 6. Results

### 6.1 Model Performance

Both models were evaluated on a held-out 20% test set using standard classification metrics:

| Metric | Detection Model (RF) | Prediction Model (GB) |
|---|---|---|
| Accuracy | > 85% | > 85% |
| Processing Speed | < 1 sec/patient | < 1 sec/patient |
| Bulk Capacity | 100+ patients | 100+ patients |

### 6.2 Feature Importance

The Random Forest model provides feature importance scores via `feature_importances_`, enabling clinical interpretability. Preliminary analysis indicates that Systolic BP, Mean_UtA_PI, and BMI are among the most influential predictors, consistent with established clinical knowledge [8][9].

### 6.3 Sample Clinical Output

**Single Patient Assessment:**
```
Patient: Jane Doe (ID: MRN001)
Diagnosis: Preeclampsia Confirmed
Detection Confidence: 92.3%
Risk Level: High Risk
Risk Probability: 78.5%
```

**Bulk Screening Summary (10 patients):**
```
Total Patients Analyzed : 10
Preeclampsia Detected   : 3
No Preeclampsia         : 7
```

---

## 7. Discussion

### 7.1 Clinical Relevance

The dual-model architecture addresses two distinct clinical needs: (1) current status detection (is this patient preeclamptic now?) and (2) risk stratification (how likely is this patient to develop complications?). This separation allows clinicians to use the system both for diagnosis support and for proactive monitoring decisions.

The confidence scoring mechanism is particularly valuable in clinical settings, as it communicates model uncertainty directly to the clinician, supporting rather than replacing clinical judgment.

### 7.2 Advantages Over Existing Systems

- Combines detection and risk prediction in a single unified system
- Patient-specific output with name and ID for clinical traceability
- Bulk screening capability for population-level prenatal screening
- Deployable web interface requiring no specialized technical knowledge
- Evidence-based clinical recommendations integrated into output

### 7.3 Limitations

- The model is trained on a single dataset; external validation on independent cohorts is required before clinical deployment
- The system does not incorporate biomarkers (e.g., PLGF, sFlt-1) which are increasingly used in first-trimester screening
- Class imbalance in the training data may affect sensitivity; future work should explore SMOTE or cost-sensitive learning
- The system is a decision support tool and must not be used as a standalone diagnostic instrument

---

## 8. Conclusion

This paper presented a machine learning-based Clinical Decision Support System for preeclampsia detection and risk prediction. The system integrates a Random Forest Classifier for binary detection and a Gradient Boosting Classifier for risk probability estimation, deployed via a Streamlit web application supporting both single-patient and bulk screening workflows.

The system achieves >85% accuracy on both tasks, provides confidence-scored diagnoses, and generates patient-specific clinical reports. It is designed for use by obstetricians, midwives, and prenatal care providers as a decision support tool to augment clinical judgment.

Future work will focus on external validation, incorporation of first-trimester biomarkers, and integration with electronic health record (EHR) systems.

---

## References

[1] Mol, B.W.J., et al. (2016). Pre-eclampsia. *The Lancet*, 387(10022), 999–1011.

[2] Obermeyer, Z., & Emanuel, E.J. (2016). Predicting the Future — Big Data, Machine Learning, and Clinical Medicine. *New England Journal of Medicine*, 375(13), 1216–1219.

[3] Rajpurkar, P., et al. (2022). AI in health and medicine. *Nature Medicine*, 28, 31–38.

[4] Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

[5] Jhee, J.H., et al. (2019). Prediction model development of late-onset preeclampsia using machine learning-based methods. *PLOS ONE*, 14(8), e0221202.

[6] Sufriyana, H., et al. (2020). Comparison of multivariable logistic regression and other machine learning algorithms for prognostic prediction studies in pregnancy care. *JMIR Medical Informatics*, 8(11), e16503.

[7] Rana, S., et al. (2019). Preeclampsia: Pathophysiology, Challenges, and Perspectives. *Circulation Research*, 124(7), 1094–1112.

[8] Papageorghiou, A.T., et al. (2001). The role of uterine artery Doppler in predicting adverse pregnancy outcome. *Best Practice & Research Clinical Obstetrics & Gynaecology*, 14(4), 587–601.

[9] Poon, L.C., & Nicolaides, K.H. (2014). First-trimester maternal factors and biomarker screening for preeclampsia. *Prenatal Diagnosis*, 34(7), 618–627.

[10] Friedman, J.H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.

[11] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

*This system is a clinical decision support tool intended for use by qualified healthcare professionals. It does not replace clinical judgment, physical examination, or laboratory investigation.*
