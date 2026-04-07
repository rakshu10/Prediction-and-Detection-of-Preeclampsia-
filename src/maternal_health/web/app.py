import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from preeclampsia_model import PreeclampsiaPredictor
from maternal_health_predictor import MaternalHealthPredictor
from enhanced_maternal_health import EnhancedMaternalHealthPredictor
from advanced_preeclampsia_predictor import AdvancedPreeclampsiaPredictor
import os

# Page configuration
st.set_page_config(
    page_title="Preeclampsia Detection System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.sub-header {
    font-size: 1.5rem;
    color: #ff7f0e;
    margin-bottom: 1rem;
}
.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
}
.risk-high {
    background-color: #ffebee;
    border-left-color: #f44336;
}
.risk-medium {
    background-color: #fff3e0;
    border-left-color: #ff9800;
}
.risk-low {
    background-color: #e8f5e8;
    border-left-color: #4caf50;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_clinical_model(model_type='baseline'):
    """Load the trained clinical model"""
    try:
        if model_type == 'advanced':
            predictor = AdvancedPreeclampsiaPredictor()
            model_path = '/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/advanced_preeclampsia_model.pkl'
        elif model_type == 'baseline':
            predictor = PreeclampsiaPredictor()
            model_path = '/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/preeclampsia_model.pkl'
        else:
            predictor = PreeclampsiaPredictor(use_advanced_features=True, feature_method=model_type)
            model_path = f'/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/preeclampsia_model_{model_type}.pkl'
        
        predictor.load_model(model_path)
        return predictor
    except Exception as e:
        st.warning(f"Clinical model ({model_type}) not found. Training with large dataset...")
        # Auto-train with large dataset
        return train_model_with_large_dataset(model_type)

def train_model_with_large_dataset(model_type='baseline'):
    """Train model using the large dataset"""
    try:
        # Load large dataset
        data = pd.read_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/datasets/large_preeclampsia_dataset.csv')
        st.info(f"Training {model_type} model with {len(data)} samples...")
        
        # Initialize predictor
        if model_type == 'advanced':
            predictor = AdvancedPreeclampsiaPredictor()
        else:
            predictor = PreeclampsiaPredictor(use_advanced_features=(model_type != 'baseline'), feature_method=model_type)
        
        # Train model
        X, y = predictor.preprocess_data(data)
        predictor.train_model(X, y)
        
        # Save model
        os.makedirs('/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models', exist_ok=True)
        if model_type == 'advanced':
            model_path = '/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/advanced_preeclampsia_model.pkl'
        else:
            model_path = f'/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/preeclampsia_model_{model_type}.pkl'
        
        predictor.save_model(model_path)
        st.success(f"Model trained and saved with {len(data)} samples!")
        return predictor
        
    except Exception as e:
        st.error(f"Failed to train model: {e}")
        return None



def main():
    st.markdown('<h1 class="main-header">🏥 Preeclampsia Detection System</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose Analysis Type", 
                               ["Clinical Analysis", "Maternal Health Risk", "Feature Selection", "About"])
    
    if page == "Clinical Analysis":
        clinical_analysis_page()
    elif page == "Maternal Health Risk":
        maternal_health_page()
    elif page == "Feature Selection":
        feature_selection_page()
    else:
        about_page()

def clinical_analysis_page():
    st.markdown('<h2 class="sub-header">📊 Clinical Data Analysis</h2>', unsafe_allow_html=True)
    
    # Model selection
    st.sidebar.subheader("Model Configuration")
    model_type = st.sidebar.selectbox(
        "Select Model Type",
        ['baseline'],
        help="Choose the prediction model type"
    )
    
    method_descriptions = {
        'baseline': 'KNN with large dataset (15,000 samples, 15 features)'
    }
    
    st.sidebar.info(f"**{model_type.upper()}**: {method_descriptions[model_type]}")
    
    # Load model
    predictor = load_clinical_model(model_type)
    if predictor is None:
        st.error(f"Please run the training script first to generate the {model_type} model.")
        return
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Patient Information")
        
        if model_type == 'advanced':
            # Advanced model inputs (Tiruneh et al.)
            age = st.number_input("Age (years)", min_value=13, max_value=53, value=30)
            bmi = st.number_input("BMI (kg/m²)", min_value=15.0, max_value=50.0, value=26.2, step=0.1)
            
            st.subheader("Pregnancy History")
            nulliparous = st.selectbox("Nulliparous (First pregnancy)", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            previous_pe = st.selectbox("Previous Preeclampsia", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            gdm_history = st.selectbox("Previous Gestational Diabetes", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            st.subheader("Medical History")
            chronic_htn = st.selectbox("Chronic Hypertension", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            diabetes = st.selectbox("Diabetes Mellitus", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            renal_disease = st.selectbox("Renal Disease", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            pcos = st.selectbox("PCOS", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            st.subheader("Family History & Lifestyle")
            fh_htn = st.selectbox("Family History of Hypertension", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            fh_diabetes = st.selectbox("Family History of Diabetes", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            fh_pe = st.selectbox("Family History of Preeclampsia", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            smoking = st.selectbox("Smoking History", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            ethnicity = st.selectbox("Ethnicity", [0, 1, 2, 3, 4], 
                                   format_func=lambda x: ["Australian/NZ/Oceanian", "Central/North-East Asian", 
                                                         "European", "Middle Eastern/North African", "Southern/South-East Asian"][x])
        else:
            # Original model inputs
            age = st.number_input("Age (years)", min_value=18, max_value=50, value=28)
            height = st.number_input("Height (cm)", min_value=140.0, max_value=200.0, value=165.0, step=0.1)
            weight = st.number_input("Weight (kg)", min_value=40.0, max_value=150.0, value=65.0, step=0.1)
            
            # Calculate BMI automatically
            bmi = weight / ((height/100) ** 2)
            st.metric("BMI", f"{bmi:.2f}")
            
            gravidity = st.number_input("Gravidity (number of pregnancies)", min_value=1, max_value=10, value=1)
            
            st.subheader("Blood Pressure")
            systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=200, value=120)
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=50, max_value=120, value=80)
            
            st.subheader("Placental Information")
            placental_side = st.selectbox("Placental Side", ["Left", "Right", "Central"])
            mean_uta_pi = st.number_input("Mean UtA PI", min_value=0.5, max_value=3.0, value=1.2, step=0.1)
            left_side_pi = st.number_input("Left Side PI", min_value=0.5, max_value=3.0, value=1.1, step=0.1)
            right_side_pi = st.number_input("Right Side PI", min_value=0.5, max_value=3.0, value=1.15, step=0.1)
            
            st.subheader("Enhanced Clinical Features")
            with st.expander("Additional Clinical Data (Optional)"):
                parity = st.number_input("Parity (previous births)", min_value=0, max_value=10, value=0)
                proteinuria = st.number_input("Proteinuria (g/L)", min_value=0.0, max_value=5.0, value=0.1, step=0.1)
                uric_acid = st.number_input("Uric Acid (mg/dL)", min_value=2.0, max_value=10.0, value=4.5, step=0.1)
                platelet_count = st.number_input("Platelet Count (×10³/μL)", min_value=50, max_value=500, value=250)
    
    with col2:
        st.subheader("Risk Assessment")
        
        if st.button("Analyze Risk", type="primary"):
            # Prepare patient data based on model type
            if model_type == 'advanced':
                patient_data = {
                    'Age': age,
                    'BMI': bmi,
                    'Nulliparous': nulliparous,
                    'PreviousPE': previous_pe,
                    'ChronicHTN': chronic_htn,
                    'Diabetes': diabetes,
                    'FamilyHistoryHTN': fh_htn,
                    'FamilyHistoryDM': fh_diabetes,
                    'FamilyHistoryPE': fh_pe,
                    'GDMHistory': gdm_history,
                    'RenalDisease': renal_disease,
                    'Smoking': smoking,
                    'PCOS': pcos,
                    'Ethnicity': ethnicity
                }
            else:
                patient_data = {
                    'Age': age,
                    'Height': height,
                    'Weight': weight,
                    'BMI': bmi,
                    'Gravidity': gravidity,
                    'Systolic_BP': systolic_bp,
                    'Diastolic_BP': diastolic_bp,
                    'Placental_Side': placental_side,
                    'Mean_UtA_PI': mean_uta_pi,
                    'Left_Side_PI': left_side_pi,
                    'Right_Side_PI': right_side_pi,
                    'Parity': parity,
                    'Proteinuria': proteinuria,
                    'Uric_Acid': uric_acid,
                    'Platelet_Count': platelet_count
                }
            
            # Make prediction
            result = predictor.predict(patient_data)
            
            # Display results based on model type
            if model_type == 'advanced':
                # Advanced model results
                probability = result.get('probability', 0)
                risk_level = result.get('risk_level', 'Unknown')
                
                if result['prediction'] == 'Preeclampsia':
                    st.error(f"⚠️ **{result['prediction']}** (Probability: {probability:.3f})")
                else:
                    st.success(f"✅ **{result['prediction']}** (Probability: {probability:.3f})")
                
                st.info(f"**Risk Level:** {risk_level}")
                st.info(f"**Model AUC:** {result.get('auc_performance', 'N/A'):.3f}")
                
            else:
                # Original model results
                risk_class = ""
                if result['risk_level'] == 'High':
                    risk_class = "risk-high"
                elif result['risk_level'] == 'Medium':
                    risk_class = "risk-medium"
                else:
                    risk_class = "risk-low"
                
                st.markdown(f"""
                <div class="metric-card {risk_class}">
                    <h3>Prediction: {result['prediction']}</h3>
                    <p><strong>Risk Level:</strong> {result['risk_level']}</p>
                    <p><strong>Preeclampsia Probability:</strong> {result.get('probability_preeclampsia', 0):.3f}</p>
                    <p><strong>Normal Probability:</strong> {result.get('probability_normal', 0):.3f}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Probability chart
            fig = go.Figure(data=[
                go.Bar(name='Probabilities', 
                      x=['Normal', 'Preeclampsia'],
                      y=[result['probability_normal'], result['probability_preeclampsia']],
                      marker_color=['green', 'red'])
            ])
            fig.update_layout(title="Prediction Probabilities", yaxis_title="Probability")
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk factors analysis
            st.subheader("Risk Factors Analysis")
            risk_factors = []
            
            if age > 35:
                risk_factors.append("Advanced maternal age (>35)")
            if bmi > 30:
                risk_factors.append("High BMI (>30)")
            if systolic_bp > 140:
                risk_factors.append("High systolic BP (>140)")
            if diastolic_bp > 90:
                risk_factors.append("High diastolic BP (>90)")
            if mean_uta_pi > 1.5:
                risk_factors.append("Elevated Mean UtA PI (>1.5)")
            
            if risk_factors:
                st.warning("Identified Risk Factors:")
                for factor in risk_factors:
                    st.write(f"• {factor}")
            else:
                st.success("No major risk factors identified")



@st.cache_resource
def load_maternal_health_model(model_type='basic'):
    """Load the trained maternal health model"""
    try:
        if model_type == 'enhanced':
            predictor = EnhancedMaternalHealthPredictor()
            model_path = '/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/enhanced_maternal_health_model.pkl'
        else:
            predictor = MaternalHealthPredictor()
            model_path = '/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/maternal_health_model.pkl'
        
        predictor.load_model(model_path)
        return predictor
    except Exception as e:
        st.warning(f"Maternal health model ({model_type}) not found. Training with large dataset...")
        return train_maternal_health_model_with_large_dataset(model_type)

def train_maternal_health_model_with_large_dataset(model_type='basic'):
    """Train maternal health model using the large dataset"""
    try:
        # Load large dataset
        data = pd.read_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/datasets/comprehensive_maternal_health.csv')
        st.info(f"Training {model_type} maternal health model with {len(data)} samples...")
        
        # Initialize predictor
        if model_type == 'enhanced':
            predictor = EnhancedMaternalHealthPredictor()
        else:
            predictor = MaternalHealthPredictor()
        
        # Train model
        X, y = predictor.preprocess_data(data)
        predictor.train_model(X, y)
        
        # Save model
        os.makedirs('/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models', exist_ok=True)
        if model_type == 'enhanced':
            model_path = '/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/enhanced_maternal_health_model.pkl'
        else:
            model_path = '/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/models/maternal_health_model.pkl'
        
        predictor.save_model(model_path)
        st.success(f"Maternal health model trained and saved with {len(data)} samples!")
        return predictor
        
    except Exception as e:
        st.error(f"Failed to train maternal health model: {e}")
        return None

def maternal_health_page():
    st.markdown('<h2 class="sub-header">🤱 Maternal Health Risk Assessment</h2>', unsafe_allow_html=True)
    
    # Model selection
    st.sidebar.subheader("Model Configuration")
    model_type = st.sidebar.selectbox(
        "Select Model Type",
        ['basic', 'enhanced'],
        help="Choose between basic ensemble model or enhanced Random Forest with SMOTE"
    )
    
    model_descriptions = {
        'basic': 'Multi-algorithm ensemble (Assaduzzaman et al.) - 69.5% accuracy',
        'enhanced': 'Optimized Random Forest with SMOTE (Thakkar et al.) - Target 94.26% accuracy'
    }
    
    st.sidebar.info(f"**{model_type.upper()}**: {model_descriptions[model_type]}")
    
    if model_type == 'enhanced':
        st.markdown("""
        This page implements **enhanced** maternal health risk prediction based on:
        **"Forecasting Maternal Women's Health Risks using Random Forest Classifier"** by Thakkar et al.
        
        **Key Features:**
        - SMOTE for class imbalance handling
        - Hyperparameter-tuned Random Forest
        - Feature selection (DiastolicBP removed)
        - Target accuracy: 94.26%
        """)
    else:
        st.markdown("""
        This page implements maternal health risk prediction based on:
        **"Early Prediction of Maternal Health Risk Factors Using Machine Learning Techniques"** by Assaduzzaman et al.
        """)
    
    # Load model
    predictor = load_maternal_health_model(model_type)
    if predictor is None:
        st.error(f"Please run the {model_type} maternal health training script first.")
        return
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Patient Information")
        
        # Input fields based on the paper
        age = st.number_input("Age (years)", min_value=15, max_value=50, value=28)
        
        st.subheader("Vital Signs")
        systolic_bp = st.number_input("Systolic Blood Pressure (mmHg)", min_value=80, max_value=200, value=120)
        diastolic_bp = st.number_input("Diastolic Blood Pressure (mmHg)", min_value=50, max_value=120, value=80)
        
        if model_type == 'enhanced':
            st.info("ℹ️ Enhanced model automatically excludes Diastolic BP as per research findings")
        
        blood_sugar = st.number_input("Blood Sugar (mmol/L)", min_value=3.0, max_value=15.0, value=5.5, step=0.1)
        body_temp = st.number_input("Body Temperature (°F)", min_value=96.0, max_value=102.0, value=98.6, step=0.1)
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=60, max_value=120, value=80)
        
        st.subheader("Enhanced Clinical Features")
        with st.expander("Additional Clinical Data (Optional)"):
            hemoglobin = st.number_input("Hemoglobin (g/dL)", min_value=8.0, max_value=18.0, value=12.5, step=0.1)
            weight_gain = st.number_input("Weight Gain (kg)", min_value=0.0, max_value=30.0, value=12.0, step=0.5)
            gestational_age = st.number_input("Gestational Age (weeks)", min_value=12, max_value=42, value=28)
        
        # Risk factor indicators
        st.subheader("Risk Indicators")
        if age < 18:
            st.warning("⚠️ Teenage pregnancy (high risk)")
        elif age > 35:
            st.warning("⚠️ Advanced maternal age (increased risk)")
        
        if systolic_bp > 140 or diastolic_bp > 90:
            st.error("🔴 Hypertension detected")
        
        if blood_sugar > 7.0:
            st.error("🔴 High blood sugar (diabetes risk)")
        elif blood_sugar < 3.5:
            st.warning("⚠️ Low blood sugar (hypoglycemia)")
        
        if body_temp > 100.4:
            st.error("🔴 Fever detected")
    
    with col2:
        st.subheader("Risk Assessment")
        
        if st.button("Assess Maternal Health Risk", type="primary"):
            # Prepare patient data
            patient_data = {
                'Age': age,
                'SystolicBP': systolic_bp,
                'DiastolicBP': diastolic_bp,
                'BS': blood_sugar,
                'BodyTemp': body_temp,
                'HeartRate': heart_rate,
                'Hemoglobin': hemoglobin,
                'WeightGain': weight_gain,
                'GestationalAge': gestational_age
            }
            
            # Make prediction
            result = predictor.predict(patient_data)
            
            # Display results with color coding
            risk_level = result['predicted_risk']
            confidence = result['confidence']
            
            if risk_level == 'High Risk':
                st.error(f"🔴 **{risk_level}** (Confidence: {confidence:.1%})")
                st.markdown("""
                **Immediate Actions Required:**
                - Seek immediate medical attention
                - Monitor vital signs closely
                - Consider hospitalization
                """)
            elif risk_level == 'Medium Risk':
                st.warning(f"🟡 **{risk_level}** (Confidence: {confidence:.1%})")
                st.markdown("""
                **Enhanced Monitoring:**
                - Increase prenatal visit frequency
                - Monitor symptoms closely
                - Follow medical advice strictly
                """)
            else:
                st.success(f"🟢 **{risk_level}** (Confidence: {confidence:.1%})")
                st.markdown("""
                **Standard Care:**
                - Continue regular prenatal visits
                - Maintain healthy lifestyle
                - Monitor for any changes
                """)
            
            # Probability breakdown
            st.subheader("Risk Probability Breakdown")
            prob_df = pd.DataFrame([
                {'Risk Level': level, 'Probability': f"{prob:.1%}"} 
                for level, prob in result['probabilities'].items()
            ])
            st.dataframe(prob_df, use_container_width=True)
            
            # Probability chart
            fig = go.Figure(data=[
                go.Bar(
                    x=list(result['probabilities'].keys()),
                    y=list(result['probabilities'].values()),
                    marker_color=['green' if 'Low' in k else 'orange' if 'Medium' in k else 'red' 
                                for k in result['probabilities'].keys()]
                )
            ])
            fig.update_layout(
                title="Risk Level Probabilities",
                xaxis_title="Risk Level",
                yaxis_title="Probability",
                yaxis=dict(tickformat='.1%')
            )
            st.plotly_chart(fig, use_container_width=True)
            
            model_info = result.get('model_used', result.get('model_type', 'Unknown'))
            st.info(f"**Model Used:** {model_info}")
            
            if model_type == 'enhanced':
                st.markdown("""
                **Enhanced Model Features:**
                - 🎯 SMOTE for balanced training data
                - 🔧 Hyperparameter-tuned Random Forest
                - 📉 Feature selection optimization
                - 🏆 Target accuracy: 94.26%
                """)
    
    # Research information
    st.subheader("Research Background")
    st.markdown("""
    This assessment is based on research by Assaduzzaman et al. that identified key maternal health risk factors:
    
    **Research Findings:**
    
    **Assaduzzaman et al. (Basic Model):**
    - Blood Sugar is the most important risk factor
    - Age is the second most significant factor
    - Random Forest achieved 90% accuracy
    
    **Thakkar et al. (Enhanced Model):**
    - Random Forest with hyperparameter tuning achieved 94.26% accuracy
    - SMOTE effectively handles class imbalance
    - Diastolic BP removal improves model performance
    - 5-fold cross-validation ensures robust evaluation
    
    **Risk Factors Considered:**
    - Maternal age (teenage pregnancy, advanced age)
    - Blood pressure (hypertension)
    - Blood sugar levels (diabetes, hypoglycemia)
    - Body temperature (infections, fever)
    - Heart rate abnormalities
    """)

def feature_selection_page():
    st.markdown('<h2 class="sub-header">🔍 Advanced Feature Selection Analysis</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    This page demonstrates advanced feature selection methods based on the research paper:
    **"Feature selection algorithms for predicting preeclampsia: A comparative approach"** by Carreno & Qiu.
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Feature Selection Methods")
        
        method_info = {
            "Imperialist Competitive Algorithm (ICA)": {
                "description": "Evolutionary algorithm based on imperialistic competition for optimal feature selection",
                "advantages": ["Global optimization", "Handles complex feature interactions", "Adaptive selection"]
            },
            "Sample Progression Discovery (SPD)": {
                "description": "Clustering method that groups correlated features to reduce dimensionality",
                "advantages": ["Preserves feature relationships", "Reduces noise", "Interpretable clusters"]
            },
            "Univariate Selection": {
                "description": "Statistical tests to select features with strongest relationship to target",
                "advantages": ["Fast computation", "Statistical significance", "Simple interpretation"]
            }
        }
        
        for method, info in method_info.items():
            with st.expander(f"🔬 {method}"):
                st.write(f"**Description:** {info['description']}")
                st.write("**Advantages:**")
                for advantage in info['advantages']:
                    st.write(f"• {advantage}")
    
    with col2:
        st.subheader("Run Analysis")
        
        if st.button("Compare Feature Selection Methods", type="primary"):
            with st.spinner("Running feature selection comparison..."):
                try:
                    # Load large dataset
                    data = pd.read_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/assets/datasets/large_preeclampsia_dataset.csv')
                    
                    # Prepare features
                    feature_columns = ['Age', 'Height', 'Weight', 'BMI', 'Gravidity', 
                                      'Systolic_BP', 'Diastolic_BP', 'Mean_UtA_PI', 
                                      'Left_Side_PI', 'Right_Side_PI']
                    
                    X = data[feature_columns].values
                    y = data['Preeclampsia'].values
                    
                    # Import and run feature selection
                    from feature_selection import AdvancedFeatureSelector
                    
                    selector = AdvancedFeatureSelector()
                    results = selector.compare_methods(X, y, ['ica', 'spd', 'univariate', 'mutual_info'])
                    
                    # Display results
                    st.success("Analysis completed!")
                    
                    # Create results dataframe
                    results_df = pd.DataFrame({
                        'Method': [],
                        'Features': [],
                        'RF AUC': [],
                        'SVM AUC': [],
                        'Average AUC': []
                    })
                    
                    for method, result in results.items():
                        if result is not None:
                            avg_auc = (result['rf_auc'] + result['svm_auc']) / 2
                            new_row = pd.DataFrame({
                                'Method': [method.upper()],
                                'Features': [result['n_features']],
                                'RF AUC': [f"{result['rf_auc']:.4f}"],
                                'SVM AUC': [f"{result['svm_auc']:.4f}"],
                                'Average AUC': [f"{avg_auc:.4f}"]
                            })
                            results_df = pd.concat([results_df, new_row], ignore_index=True)
                    
                    st.subheader("Results Comparison")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Best method
                    best_method, best_result = selector.get_best_method()
                    if best_method:
                        st.success(f"🏆 Best Method: **{best_method.upper()}** with Average AUC: **{(best_result['rf_auc'] + best_result['svm_auc'])/2:.4f}**")
                    
                except Exception as e:
                    st.error(f"Error running analysis: {e}")
        
        st.info("📊 The comparison will show AUC scores for Random Forest and SVM classifiers using different feature selection methods.")
    
    # Research background
    st.subheader("Research Background")
    st.markdown("""
    The implemented methods are based on research showing that:
    
    - **ICA** achieved ~90% accuracy in proteomics-based preeclampsia prediction
    - **SPD clustering** effectively handles high-dimensional biological data
    - **Feature selection** is crucial for omics data analysis due to the curse of dimensionality
    - **Early pregnancy** data (first two trimesters) may be more predictive than late pregnancy data
    
    These methods help identify the most relevant biomarkers and clinical features for accurate preeclampsia prediction.
    """)

def about_page():
    st.markdown('<h2 class="sub-header">ℹ️ About This System</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ## Preeclampsia Detection System
    
    This system implements machine learning techniques for early detection of preeclampsia, 
    a serious pregnancy complication that affects 5-8% of pregnancies worldwide.
    
    ### Features:
    
    #### 🩺 Clinical Analysis
    - **K-Nearest Neighbors (KNN) Classification** with hyperparameter tuning
    - Analysis of clinical features including:
      - Maternal age, height, weight, BMI
      - Blood pressure measurements
      - Gravidity (number of pregnancies)
      - Placental location and indices
      - Uterine artery pulsatility index (UtA PI)
    
    
    ### Performance Metrics:
    - **Accuracy:** Model's overall correctness
    - **Precision:** Proportion of correct positive predictions
    - **Recall:** Ability to identify all positive cases
    - **F1 Score:** Harmonic mean of precision and recall
    - **ROC-AUC:** Area under the receiver operating characteristic curve
    
    ### Risk Levels:
    - 🟢 **Low Risk:** Probability < 0.3
    - 🟡 **Medium Risk:** Probability 0.3 - 0.7
    - 🔴 **High Risk:** Probability > 0.7
    
    ### Important Note:
    This system is for research and educational purposes. Always consult with healthcare 
    professionals for medical decisions.
    
    ### References:
    Based on the research paper: "Analysis and Detection of Preeclampsia using Machine Learning Techniques"
    by S.Maheswari et al., published in ICSCNA-2024.
    """)
    
    # Model performance visualization
    st.subheader("Expected Model Performance")
    
    # Sample performance data
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
        'Normal': [0.96, 1.00, 0.94, 0.97],
        'Preeclampsia': [0.96, 0.88, 1.00, 0.93]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    
    fig = px.bar(df_metrics, x='Metric', y=['Normal', 'Preeclampsia'], 
                 title="Model Performance Metrics",
                 barmode='group')
    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()