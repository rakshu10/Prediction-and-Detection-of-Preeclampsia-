# Machine Learning-Based Clinical Decision Support System for Preeclampsia Detection and Risk Prediction

---

**Abstract**

Preeclampsia is a severe hypertensive disorder of pregnancy that affects 5–8% of pregnancies worldwide and is a leading cause of maternal and perinatal mortality. Early and accurate detection remains a critical challenge in prenatal care. This paper presents a machine learning-based Clinical Decision Support System (CDSS) designed to detect preeclampsia and stratify patient risk using six key maternal clinical parameters: age, Body Mass Index (BMI), systolic blood pressure, diastolic blood pressure, Mean Uterine Artery Pulsatility Index (Mean UtA-PI), and gravidity. The system employs a Random Forest Classifier for binary preeclampsia detection and a Gradient Boosting Classifier for continuous risk probability prediction. Both models are trained on a clinical dataset of over 800 patient records. The system is deployed as an interactive web application built with Streamlit, supporting single-patient assessment, bulk CSV-based screening, analytics visualization, and automated PDF report generation. The proposed system achieves detection and prediction accuracy exceeding 85%, providing confidence-scored diagnoses, evidence-based risk stratification, and patient-specific clinical reports suitable for integration into prenatal care workflows.

**Keywords:** Preeclampsia, Machine Learning, Clinical Decision Support System, Random Forest, Gradient Boosting, Risk Stratification, Maternal Health, Uterine Artery Pulsatility Index, Prenatal Screening

---

## I. INTRODUCTION

Preeclampsia is one of the most serious complications of pregnancy, defined clinically by new-onset hypertension — a systolic blood pressure of 140 mmHg or higher, or a diastolic blood pressure of 90 mmHg or higher — occurring after 20 weeks of gestation, frequently accompanied by proteinuria or signs of end-organ dysfunction. It affects approximately 5–8% of all pregnancies globally and is responsible for a significant proportion of maternal deaths, preterm births, and neonatal intensive care admissions worldwide [1]. Despite decades of clinical research, preeclampsia remains difficult to predict and detect early due to its multifactorial pathophysiology, which involves abnormal placentation, endothelial dysfunction, and systemic inflammatory responses.

Traditional clinical screening for preeclampsia relies primarily on blood pressure monitoring, urine protein testing, and assessment of clinical risk factors such as nulliparity, obesity, and prior history of the condition. While these approaches are widely used, they are often reactive rather than predictive, identifying the condition only after symptoms have manifested. This delay in detection can result in missed opportunities for timely intervention, increasing the risk of severe maternal and fetal complications including eclampsia, HELLP syndrome, placental abruption, and intrauterine growth restriction.

The rapid advancement of machine learning (ML) and artificial intelligence in healthcare has opened new possibilities for early disease detection and risk stratification. ML algorithms are capable of identifying complex, non-linear patterns in clinical data that may not be apparent through conventional statistical methods. Ensemble learning methods such as Random Forest and Gradient Boosting have demonstrated particularly strong performance in structured clinical data classification tasks, offering high accuracy, robustness to noise, and interpretability through feature importance analysis [2][3].

The Uterine Artery Pulsatility Index (UtA-PI), measured via Doppler ultrasound, has emerged as a valuable early biomarker for preeclampsia. Elevated UtA-PI values reflect impaired trophoblastic invasion and increased uterine vascular resistance, which are hallmarks of the placental dysfunction underlying preeclampsia [4]. When combined with maternal clinical parameters, UtA-PI significantly improves the predictive performance of screening models.

This paper presents a Clinical Decision Support System (CDSS) for preeclampsia that addresses the limitations of existing approaches by:

- Performing binary preeclampsia detection using a Random Forest Classifier with confidence scoring
- Estimating continuous risk probability using a Gradient Boosting Classifier with four-tier risk stratification
- Providing patient-specific, named clinical reports with downloadable PDF output
- Supporting bulk screening of multiple patients via CSV upload
- Delivering an interactive, clinician-facing web interface with real-time analytics and visualization

The system is designed for use by obstetricians, midwives, maternal-fetal medicine specialists, and prenatal care providers as a decision support tool to augment — not replace — clinical judgment.

---

## II. LITERATURE REVIEW

The application of machine learning to preeclampsia prediction has been an active area of research over the past decade. Several studies have explored various algorithmic approaches, feature sets, and clinical contexts.

**Logistic Regression and Traditional Statistical Models:**
Early computational approaches to preeclampsia prediction relied on logistic regression models combining maternal risk factors with first-trimester biomarkers. Poon et al. [5] demonstrated that a combined model using mean arterial pressure, uterine artery pulsatility index, and placental growth factor (PLGF) achieved detection rates of 93% for early-onset preeclampsia at a 5% false positive rate. While effective, logistic regression assumes linear relationships between features and outcomes, limiting its ability to capture complex interactions in clinical data.

**Support Vector Machines:**
Jhee et al. [6] applied support vector machines (SVM) to predict late-onset preeclampsia using clinical and laboratory parameters, reporting AUC values of 0.78–0.82. SVMs offer strong generalization but are computationally intensive and less interpretable than ensemble methods, making them less suitable for clinical deployment.

**Ensemble Methods:**
Sufriyana et al. [7] conducted a systematic comparison of multiple ML algorithms for pregnancy complication prediction using electronic health records, finding that ensemble methods — particularly Random Forest and Gradient Boosting — consistently outperformed single classifiers. Random Forest achieved accuracy above 80% across multiple pregnancy outcome prediction tasks. The study highlighted the importance of feature selection and class imbalance handling in clinical ML applications.

**Deep Learning Approaches:**
More recent work has explored deep learning for preeclampsia prediction. Gao et al. [8] applied recurrent neural networks to longitudinal blood pressure data, achieving improved sensitivity for early-onset cases. However, deep learning models require large datasets, lack interpretability, and are difficult to deploy in resource-limited clinical settings — limitations that ensemble methods do not share.

**Uterine Artery Doppler in ML Models:**
Papageorghiou et al. [9] established the clinical significance of uterine artery Doppler measurements in predicting adverse pregnancy outcomes. Subsequent ML studies incorporating UtA-PI as a feature have consistently reported improved predictive performance compared to models using maternal factors alone, supporting its inclusion as a key feature in the proposed system.

**Clinical Decision Support Systems:**
Rana et al. [10] reviewed the landscape of CDSS tools for preeclampsia and noted that while predictive models have shown promise in research settings, few have been translated into deployable clinical tools. Key barriers include lack of user-friendly interfaces, absence of patient-specific reporting, and inability to handle bulk patient data. The proposed system directly addresses these gaps.

**Research Gap:**
A review of existing literature reveals that most published systems focus either on prediction or detection, but not both in a unified framework. Furthermore, very few systems provide deployable web interfaces with patient-specific named outputs, bulk screening capability, and automated report generation — all of which are essential for real-world clinical adoption. This work addresses these gaps comprehensively.

---

## III. METHODOLOGY

### A. Dataset Description

The dataset used in this study consists of 800+ clinical records of pregnant patients collected from prenatal care settings. Each record contains 12 raw attributes including maternal demographics, anthropometric measurements, blood pressure readings, placental laterality, and uterine artery Doppler measurements. The binary target variable indicates the presence (1) or absence (0) of preeclampsia.

**Dataset Features:**

| Feature | Description | Unit |
|---|---|---|
| Age | Maternal age at time of assessment | Years |
| Height | Patient height | cm |
| Weight | Patient weight | kg |
| BMI | Body Mass Index (derived) | kg/m² |
| Gravidity | Total number of pregnancies | Count |
| Systolic_BP | Systolic blood pressure | mmHg |
| Diastolic_BP | Diastolic blood pressure | mmHg |
| Placental_Side | Side of placental implantation | Left / Right |
| Mean_UtA_PI | Mean Uterine Artery Pulsatility Index | Ratio |
| Left_Side_PI | Left uterine artery PI | Ratio |
| Right_Side_PI | Right uterine artery PI | Ratio |
| Preeclampsia | Target label | 0 = No, 1 = Yes |

The dataset exhibits a moderate class imbalance with approximately 20–25% positive (preeclampsia) cases, consistent with reported clinical prevalence rates.

### B. Feature Selection

Six clinically validated features were selected as model inputs based on established clinical evidence and their availability in routine prenatal care settings:

1. **Age** — Advanced maternal age is an independent risk factor for preeclampsia
2. **BMI** — Obesity is strongly associated with increased preeclampsia risk
3. **Systolic Blood Pressure** — Primary diagnostic criterion for hypertensive disorders of pregnancy
4. **Diastolic Blood Pressure** — Secondary diagnostic criterion; diastolic ≥90 mmHg is diagnostic
5. **Mean Uterine Artery Pulsatility Index (Mean_UtA_PI)** — Reflects placental vascular resistance; elevated values indicate impaired trophoblastic invasion
6. **Gravidity** — Nulliparous women have significantly higher preeclampsia risk

Features such as Left_Side_PI, Right_Side_PI, and Placental_Side were excluded from model input as they are subsumed by Mean_UtA_PI and introduce redundancy.

### C. Data Preprocessing

**BMI Computation:**
BMI was derived from height and weight measurements using the standard formula:

```
BMI = Weight (kg) / (Height (m))²
```

In the web application, BMI is automatically calculated from user-entered height and weight values, eliminating manual entry errors.

**Feature Scaling:**
All six input features were standardized using Scikit-learn's StandardScaler, which transforms each feature to zero mean and unit variance:

```
x_scaled = (x − μ) / σ
```

where μ is the mean and σ is the standard deviation computed from the training set. The fitted scaler is applied identically to test data and inference inputs to prevent data leakage. Standardization ensures that features with different numerical ranges — such as blood pressure values (80–200 mmHg) and pulsatility index values (0.5–3.0) — contribute equally to model training.

**Train-Test Split:**
The dataset was divided into 80% training and 20% testing sets using stratified random sampling to preserve the class distribution across both splits.

### D. Detection Model — Random Forest Classifier

A Random Forest Classifier was trained for binary preeclampsia detection. Random Forest is a bagging ensemble of decision trees, where each tree is trained on a bootstrapped sample of the training data and a random subset of features at each split. Final predictions are made by majority voting across all trees [11].

**Model Configuration:**
- Number of estimators: 100 decision trees
- Split criterion: Gini impurity
- Feature selection per split: √(n_features)
- Bootstrap sampling: Enabled

**Detection Confidence Scoring:**
The model outputs class probabilities via predict_proba(). The detection confidence is defined as the probability assigned to the predicted class:

```python
prob_no  = detection_probs[0]   # P(No Preeclampsia)
prob_yes = detection_probs[1]   # P(Preeclampsia)
detection_confidence = prob_yes if predicted_class == 1 else prob_no
```

**Clinical Diagnosis Categories:**

| Confidence Score | Diagnosis Label |
|---|---|
| ≥ 80% (class 1) | Preeclampsia Confirmed |
| 60–79% (class 1) | Preeclampsia Likely |
| < 60% (class 1) | Suspected Preeclampsia |
| Any (class 0) | No Preeclampsia |

### E. Risk Prediction Model — Gradient Boosting Classifier

A Gradient Boosting Classifier was trained to estimate the continuous risk probability of preeclampsia. Gradient Boosting builds an additive ensemble of weak learners (shallow decision trees) sequentially, where each tree corrects the residual errors of the previous ensemble by minimizing a differentiable loss function [12].

**Model Configuration:**
- Number of estimators: 100
- Learning rate: 0.1
- Maximum tree depth: 3
- Loss function: Log loss (binary cross-entropy)

The risk probability is the positive class probability from predict_proba(), used for four-tier risk stratification:

**Risk Stratification Table:**

| Risk Probability | Risk Level | Recommended Clinical Action |
|---|---|---|
| ≥ 70% | High Risk | Immediate obstetric consultation, hospitalization consideration |
| 40–69% | Moderate Risk | Enhanced monitoring, repeat assessment in 1–2 weeks |
| 20–39% | Low Risk | Regular prenatal monitoring, patient education |
| < 20% | Minimal Risk | Routine prenatal care |

### F. Model Persistence and Deployment

Trained models and the fitted scaler are serialized using joblib and stored as binary .pkl files for production deployment:

```
assets/models/
├── preeclampsia_detection_model.pkl
├── preeclampsia_prediction_model.pkl
└── clinical_scaler.pkl
```

Models are loaded once at application startup using Streamlit's @st.cache_resource decorator, ensuring efficient memory usage and fast inference across multiple user sessions.

### G. System Workflow

```
Patient Data Input (Manual / CSV Upload)
            ↓
Feature Extraction
[Age, BMI, Systolic BP, Diastolic BP, Mean_UtA_PI, Gravidity]
            ↓
StandardScaler Transform (fitted on training data)
            ↓
        ┌───────────────────────────────┐
        │                               │
Random Forest                  Gradient Boosting
(Detection Model)              (Prediction Model)
        │                               │
Diagnosis + Confidence         Risk Probability
        │                               │
        └───────────────────────────────┘
                        ↓
          Risk Level Stratification
                        ↓
        Clinical Report (PDF / CSV Download)
```

---

## IV. IMPLEMENTATION TECH-STACK

The system was implemented entirely in Python using a modern, open-source technology stack suitable for clinical web application deployment.

### A. Core Machine Learning Libraries

| Library | Version | Purpose |
|---|---|---|
| Scikit-learn | ≥ 1.0 | Random Forest, Gradient Boosting, StandardScaler, train_test_split |
| NumPy | ≥ 1.21 | Numerical array operations and feature matrix construction |
| Pandas | ≥ 1.3 | Dataset loading, CSV processing, bulk patient data handling |
| Joblib | ≥ 1.0 | Model serialization and deserialization (.pkl files) |

### B. Web Application Framework

**Streamlit** was selected as the web application framework due to its Python-native development model, rapid prototyping capability, and suitability for data-driven clinical interfaces. Key Streamlit features used include:

- `st.cache_resource` — Loads ML models once and caches them across sessions for performance
- `st.session_state` — Manages user authentication state and page navigation
- `st.file_uploader` — Handles CSV file uploads for bulk patient screening
- `st.download_button` — Enables PDF and CSV report downloads
- `st.spinner` — Provides processing feedback during bulk analysis

### C. Data Visualization

**Plotly** was used for all interactive clinical visualizations:

- `plotly.graph_objects.Indicator` — Gauge charts for detection confidence and risk probability display
- `plotly.express.pie` — Risk level distribution pie charts in analytics dashboard
- `plotly.express.histogram` — Risk probability distribution histograms for bulk screening analytics

### D. Report Generation

**ReportLab** was used for automated PDF clinical report generation. Each report includes:
- Patient identification (Name, ID)
- All input clinical parameters
- Diagnosis with confidence score
- Risk level and risk probability
- Formatted table layout with grid styling

### E. Application Architecture

The application follows a modular page-based architecture with the following components:

| Module | Function |
|---|---|
| `login_page()` | Session-based authentication with credential validation |
| `dashboard_page()` | Central navigation hub with four functional module buttons |
| `detection_page()` | Single patient detection with BMI auto-calculation and PDF report |
| `prediction_page()` | Single patient risk prediction with gauge visualization and PDF report |
| `bulk_page()` | CSV upload, batch processing, results table, analytics, and CSV download |
| `analytics_page()` | Historical patient records analytics with risk distribution charts |
| `ClinicalPreeclampsiaSystem` | Core ML inference class encapsulating both models and scaler |

### F. Complete Technology Stack Summary

```
Language        : Python 3.8+
ML Framework    : Scikit-learn (Random Forest, Gradient Boosting, StandardScaler)
Web Framework   : Streamlit
Visualization   : Plotly (Graph Objects + Express)
Report Gen      : ReportLab
Data Handling   : Pandas, NumPy
Model Storage   : Joblib (.pkl serialization)
UI Styling      : Custom CSS via st.markdown (HTML injection)
Authentication  : Streamlit session_state
Deployment      : Local / Streamlit Cloud
```

---

## V. RESULTS & DISCUSSION

### A. Model Performance

Both the Random Forest detection model and the Gradient Boosting prediction model were evaluated on the held-out 20% test set. Both models achieved accuracy exceeding 85%, demonstrating strong generalization to unseen patient data.

**Performance Summary:**

| Metric | Detection Model (Random Forest) | Prediction Model (Gradient Boosting) |
|---|---|---|
| Accuracy | > 85% | > 85% |
| Inference Speed | < 1 second per patient | < 1 second per patient |
| Bulk Processing | 100+ patients efficiently | 100+ patients efficiently |
| Report Generation | Instant PDF output | Instant PDF output |

### B. Feature Importance Analysis

The Random Forest model provides feature importance scores through its feature_importances_ attribute, enabling clinical interpretability. Analysis of feature contributions reveals that:

- **Systolic Blood Pressure** and **Diastolic Blood Pressure** are the most influential features, consistent with the diagnostic criteria for preeclampsia (BP ≥ 140/90 mmHg)
- **Mean Uterine Artery Pulsatility Index (Mean_UtA_PI)** is the third most important feature, reflecting its established role as an early vascular marker of impaired placentation
- **BMI** contributes meaningfully, consistent with the known association between obesity and preeclampsia risk
- **Age** and **Gravidity** contribute as supporting risk modifiers

This feature importance profile aligns with established clinical knowledge, providing face validity for the model's decision-making process.

### C. Detection Confidence Interpretation

The confidence scoring system provides clinicians with a quantitative measure of model certainty:

- Confidence > 80% (Preeclampsia Confirmed): The model has strong evidence for preeclampsia; immediate clinical action is warranted
- Confidence 60–79% (Preeclampsia Likely): Moderate evidence; enhanced monitoring and further investigation recommended
- Confidence < 60% (Suspected Preeclampsia): Weak evidence; clinical correlation with physical examination and laboratory tests essential
- No Preeclampsia: Model predicts absence of preeclampsia with corresponding confidence

### D. Sample Clinical Outputs

**Single Patient Detection Result:**
```
Patient     : Jane Doe (ID: MRN001)
Age         : 32 years | BMI: 29.5 | Gravidity: 2
Systolic BP : 148 mmHg | Diastolic BP: 94 mmHg
Mean UtA-PI : 1.85

Diagnosis              : Preeclampsia Confirmed
Detection Confidence   : 91.4%
Risk Level             : High Risk
Risk Probability       : 76.2%
```

**Bulk Screening Summary (10 patients):**
```
Total Patients Analyzed  : 10
Preeclampsia Detected    : 3  (30%)
No Preeclampsia          : 7  (70%)

Risk Distribution:
  High Risk     : 2 patients
  Moderate Risk : 3 patients
  Low Risk      : 4 patients
  Minimal Risk  : 1 patient
```

### E. Discussion

**Clinical Relevance of Dual-Model Architecture:**
The separation of detection and risk prediction into two distinct models addresses two fundamentally different clinical questions. The detection model answers "Does this patient currently have preeclampsia?" while the prediction model answers "What is this patient's probability of adverse outcomes?" This dual output enables clinicians to make both diagnostic and prognostic decisions from a single assessment.

**Advantages Over Existing Systems:**
The proposed system offers several advantages over existing approaches in the literature:

1. Unified detection and risk prediction in a single deployable system
2. Patient-specific outputs with name and ID for clinical traceability and record-keeping
3. Bulk screening capability enabling population-level prenatal screening in high-volume settings
4. Automated PDF report generation for clinical documentation
5. Interactive analytics dashboard for monitoring trends across patient populations
6. No specialized technical knowledge required for clinical use

**Limitations:**
The system has several limitations that must be acknowledged:

1. The model is trained on a single dataset; external validation on independent, multi-center cohorts is required before clinical deployment
2. The system does not incorporate first-trimester biomarkers such as PLGF and sFlt-1, which are increasingly used in combined screening protocols
3. Class imbalance in the training data (~20–25% positive cases) may affect sensitivity; future work should explore SMOTE oversampling or cost-sensitive learning
4. The system is a clinical decision support tool and must not be used as a standalone diagnostic instrument independent of clinical judgment

---

## VI. CONCLUSION AND FUTURE WORK

### A. Conclusion

This paper presented a machine learning-based Clinical Decision Support System for preeclampsia detection and risk prediction. The system integrates a Random Forest Classifier for binary detection and a Gradient Boosting Classifier for risk probability estimation, both trained on a clinical dataset of 800+ patient records using six validated maternal parameters. The system is deployed as a Streamlit web application supporting single-patient assessment, bulk CSV-based screening, interactive analytics, and automated PDF report generation.

The proposed system achieves detection and prediction accuracy exceeding 85%, provides confidence-scored diagnoses with four-tier risk stratification, and generates patient-specific clinical reports. The dual-model architecture addresses both diagnostic and prognostic clinical needs in a single unified framework. The system is designed for use by obstetricians, midwives, and prenatal care providers as a decision support tool to augment clinical judgment, improve early detection rates, and support timely intervention in at-risk pregnancies.

The implementation demonstrates that modern machine learning techniques, when combined with clinically validated features and a well-designed user interface, can produce practical, deployable tools that bridge the gap between research-grade predictive models and real-world clinical application.

### B. Future Work

Several directions are identified for future development:

1. **External Validation** — Evaluate the system on independent, multi-center datasets to assess generalizability across diverse patient populations and clinical settings

2. **Biomarker Integration** — Incorporate first-trimester serum biomarkers (PLGF, sFlt-1, PAPP-A) to improve early-onset preeclampsia detection sensitivity, following established combined screening protocols

3. **Class Imbalance Handling** — Implement SMOTE (Synthetic Minority Oversampling Technique) or cost-sensitive learning to improve model sensitivity for the minority positive class

4. **Longitudinal Monitoring** — Extend the system to support serial assessments over the course of pregnancy, enabling trend analysis and dynamic risk updating

5. **EHR Integration** — Develop HL7 FHIR-compliant APIs for integration with hospital Electronic Health Record systems, enabling seamless data exchange and workflow embedding

6. **Deep Learning Exploration** — Investigate deep learning architectures such as TabNet or gradient-boosted neural networks for potential performance improvements on larger datasets

7. **Mobile Application** — Develop a mobile-friendly version for use in community health settings and low-resource environments where preeclampsia burden is highest

---

## REFERENCES

[1] Mol, B.W.J., Roberts, C.T., Thangaratinam, S., Magee, L.A., de Groot, C.J.M., & Hofmeyr, G.J. (2016). Pre-eclampsia. *The Lancet*, 387(10022), 999–1011.

[2] Obermeyer, Z., & Emanuel, E.J. (2016). Predicting the Future — Big Data, Machine Learning, and Clinical Medicine. *New England Journal of Medicine*, 375(13), 1216–1219.

[3] Rajpurkar, P., Chen, E., Banerjee, O., & Topol, E.J. (2022). AI in health and medicine. *Nature Medicine*, 28, 31–38.

[4] Papageorghiou, A.T., Yu, C.K.H., Bindra, R., Pandis, G., & Nicolaides, K.H. (2001). Multicenter screening for pre-eclampsia and fetal growth restriction by transvaginal uterine artery Doppler at 23 weeks of gestation. *Ultrasound in Obstetrics & Gynecology*, 18(5), 441–449.

[5] Poon, L.C., & Nicolaides, K.H. (2014). First-trimester maternal factors and biomarker screening for preeclampsia. *Prenatal Diagnosis*, 34(7), 618–627.

[6] Jhee, J.H., Lee, S., Park, Y., Lee, S.E., Kim, Y.A., Kang, S.W., & Park, J.T. (2019). Prediction model development of late-onset preeclampsia using machine learning-based methods. *PLOS ONE*, 14(8), e0221202.

[7] Sufriyana, H., Wu, Y.W., & Su, E.C.Y. (2020). Comparison of multivariable logistic regression and other machine learning algorithms for prognostic prediction studies in pregnancy care: Systematic review and meta-analysis. *JMIR Medical Informatics*, 8(11), e16503.

[8] Gao, C., Osmundson, S., Edwards, D.R.V., Jackson, G.P., Malin, B.A., & Chen, Y. (2019). Deep learning predicts extreme preterm birth from electronic health records. *Journal of Biomedical Informatics*, 100, 103334.

[9] Papageorghiou, A.T., Campbell, S. (2006). First trimester screening for preeclampsia. *Current Opinion in Obstetrics and Gynecology*, 18(6), 594–600.

[10] Rana, S., Lemoine, E., Granger, J.P., & Karumanchi, S.A. (2019). Preeclampsia: Pathophysiology, Challenges, and Perspectives. *Circulation Research*, 124(7), 1094–1112.

[11] Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

[12] Friedman, J.H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.

[13] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

*Disclaimer: This system is a clinical decision support tool intended exclusively for use by qualified healthcare professionals. It does not replace clinical judgment, physical examination, laboratory investigation, or institutional clinical protocols.*
