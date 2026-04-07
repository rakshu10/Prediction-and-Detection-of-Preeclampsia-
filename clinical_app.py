"""
Clinical Preeclampsia Detection & Prediction Web Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import io
import os
import base64
import plotly.express as px
from datetime import datetime
from clinical_preeclampsia_system import ClinicalPreeclampsiaSystem
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.units import inch


def set_login_background(image_file):
    # Open and encode image
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    
    # Inject CSS for background only for login page
    st.markdown(
        f"""
        <style>
        /* Login page background */
        .stApp {{
            background-image: url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


def set_background_image_local(image_file):
    # Open image and encode to base64
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    
    st.markdown(
        f"""
        <style>
        /* Main page background */
        .stApp {{
            background-image: url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        /* Optional: make sidebar semi-transparent */
        .css-1d391kg {{
            background-color: rgba(255, 255, 255, 0.85);
        }}

        /* Optional: headings color */
        h1, h2, h3, h4, h5, h6 {{
            color: #555555;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )



# --------------------------------------------------
# LOAD ML SYSTEM ONCE
# --------------------------------------------------

@st.cache_resource
def load_system():
    system = ClinicalPreeclampsiaSystem()
    system.load_models()
    return system

system = load_system()

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Clinical Preeclampsia System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Fix username/password text color
st.markdown(
    """
    <style>
    input[type="text"], input[type="password"] {
        color: black !important;
    background-color: white !important;
        font-size: 18px;
        font-weight: bold;
    }
    ::placeholder {
        color: #dddddd !important;
        opacity: 1;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# CUSTOM BACKGROUND IMAGE
# --------------------------------------------------
# Set background image (relative path to your image)
set_background_image_local(r"C:/Users/Rakshitha V B/Downloads/preclam/assets/images/image5.jpg")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "page" not in st.session_state:
    st.session_state.page = "dashboard"

# --------------------------------------------------
# LOGIN PAGE
# --------------------------------------------------

def login_page():

       # Set login page background
    set_login_background(r"C:/Users/Rakshitha V B/Downloads/preclam/assets/images/image2.jpg")   # <-- use relative path to your image

    st.markdown("<h1 style='text-align:center; color:black; font-size:60px;'>Clinical Preeclampsia System</h1>", unsafe_allow_html=True)

    left, center, right = st.columns([3,2,3])
    with center:
        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True):
            if user == "admin" and pwd == "password@123":
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid Credentials")




# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

def dashboard_page():

    # ------------------- BACK BUTTON -------------------
    col1, col2, col3, col4 = st.columns([1,6,1,1])
    with col1:
        if st.button("Back to Login"):
            st.session_state.logged_in = False
            st.session_state.page = "dashboard"
            st.rerun()
    
    # ------------------- DASHBOARD HEADING -------------------
    st.markdown(
        "<h2 style='text-align:center;color:#0D47A1;'>Clinical Decision Dashboard</h2>",
        unsafe_allow_html=True
    )

    # ------------------- DASHBOARD BUTTONS -------------------

    left, center, right = st.columns([2,2,1])

    with center:

        if st.button("Preeclampsia Detection"):
            st.session_state.page = "detection"
            st.rerun()

        if st.button("Risk Prediction"):
            st.session_state.page = "prediction"
            st.rerun()

        if st.button("Analytics Dashboard"):
            st.session_state.page = "analytics"
            st.rerun()

        if st.button("Bulk Screening"):
            st.session_state.page = "bulk"
            st.rerun()
# --------------------------------------------------
# TOP NAVIGATION
# --------------------------------------------------

def top_navigation():
    col1, col2, col3 = st.columns([6,1,1])

    with col2:
        if st.button("🏠 Dashboard", key="nav_dashboard", use_container_width=True):
            st.session_state.page = "dashboard"
            st.rerun()

    with col3:
        if st.button("🚪 Logout", key="nav_logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.page = "dashboard"
            st.rerun()

# --------------------------------------------------
# PDF GENERATOR
# --------------------------------------------------

reference_ranges = {
    "Age": "18 - 45 years",
    "BMI": "18.5 - 24.9",
    "Systolic BP": "90 - 120 mmHg",
    "Diastolic BP": "60 - 80 mmHg",
    "Mean UtA PI": "0.6 - 1.2",
    "Gravidity": "1 - 5",
    "Blood Sugar": "70 - 140 mg/dL"
}

def generate_detection_report(data):

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)

    elements = []
    styles = getSampleStyleSheet()

    elements.append(
        Paragraph("Clinical Preeclampsia Detection Report", styles["Heading1"])
    )
    elements.append(Spacer(1, 0.3 * inch))

    # ---------------- PATIENT DETAILS ----------------
    patient_table = [
        ["Patient Name", data["name"]],
        ["Patient ID", data["id"]],
    ]

    table1 = Table(patient_table, colWidths=[2.5 * inch, 3 * inch])
    table1.setStyle(TableStyle([
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey)
    ]))

    elements.append(table1)
    elements.append(Spacer(1, 0.3 * inch))

    # ---------------- CLINICAL PARAMETERS ----------------
    parameter_table = [
        ["Parameter", "Patient Value", "Normal Range"],

        ["Age", str(data["age"]), reference_ranges["Age"]],
        ["BMI", str(data["bmi"]), reference_ranges["BMI"]],
        ["Blood Sugar", str(data["sugar"]), reference_ranges["Blood Sugar"]],
        ["Systolic BP", str(data["systolic"]), reference_ranges["Systolic BP"]],
        ["Diastolic BP", str(data["diastolic"]), reference_ranges["Diastolic BP"]],
        ["Mean UtA PI", str(data["mean_uta_pi"]), reference_ranges["Mean UtA PI"]],
        ["Gravidity", str(data["gravidity"]), reference_ranges["Gravidity"]],
    ]

    table2 = Table(parameter_table, colWidths=[2.2 * inch, 1.5 * inch, 2.3 * inch])

    table2.setStyle(TableStyle([
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("ALIGN",(1,1),(-1,-1),"CENTER")
    ]))

    elements.append(table2)
    elements.append(Spacer(1, 0.3 * inch))

    # ---------------- AI DIAGNOSIS ----------------
    diagnosis_table = [
        ["Diagnosis", data["diagnosis"]],
        ["Detection Confidence", data["confidence"]],
        ["Risk Level", data["risk"]],
        ["Risk Probability", data["risk_prob"]],
    ]

    table3 = Table(diagnosis_table, colWidths=[2.5 * inch, 3 * inch])

    table3.setStyle(TableStyle([
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey)
    ]))

    elements.append(table3)

    doc.build(elements)

    buffer.seek(0)
    return buffer

# --------------------------------------------------
# SAVE PATIENT RECORD FUNCTION
# --------------------------------------------------

def save_patient_record(data):

    file_path = "patient_records.csv"

    df = pd.DataFrame([data])

    if os.path.exists(file_path):
        df.to_csv(file_path, mode="a", header=False, index=False)
    else:
        df.to_csv(file_path, index=False)


# --------------------------------------------------
# DETECTION PAGE
# --------------------------------------------------

def detection_page():

    top_navigation()
    st.markdown("## 🩺 Preeclampsia Detection")

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Patient Name")
        age = st.number_input("Age", 18, 50)

        # Height & Weight instead of manual BMI
        height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=220.0)
        weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0)

        # ✅ NEW: Blood Sugar
        sugar = st.number_input(
            "Fasting Blood Sugar (mg/dL)",
            min_value=60,
            max_value=200,
            value=90
        )

    # BMI Calculation
    if height_cm > 0:
        bmi = weight_kg / ((height_cm / 100) ** 2)
        st.metric("Calculated BMI", round(bmi, 2))
    else:
        bmi = 0

    gravidity = st.number_input("Gravidity", 1, 10)

    with col2:
        pid = st.text_input("Patient ID")
        systolic = st.number_input("Systolic BP", 80, 200)
        diastolic = st.number_input("Diastolic BP", 50, 130)
        mean_uta_pi = st.number_input("Mean Uterine Artery PI", 0.5, 3.0)

    if st.button("Run Clinical Detection", use_container_width=True):

        # ⚠ DO NOT add sugar to model features
        patient_data = {
            "patient_name": name,
            "patient_id": pid,
            "age": age,
            "bmi": bmi,
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "mean_uta_pi": mean_uta_pi,
            "gravidity": gravidity
        }

        result = system.analyze_single_patient(patient_data)
        st.session_state.all_results.append(result)

        # ---------------- SAVE RECORD ----------------
        record = {
            "Patient Name": name,
            "Patient ID": pid,
            "Age": age,
            "BMI": bmi,
            "Blood Sugar": sugar,  # ✅ Added here
            "Systolic BP": systolic,
            "Diastolic BP": diastolic,
            "Mean UtA PI": mean_uta_pi,
            "Gravidity": gravidity,
            "Diagnosis": result["diagnosis"],
            "Risk Level": result["risk_level"],
            "Risk Probability": result["risk_probability"],
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        save_patient_record(record)

        # ---------------- RESULT DISPLAY ----------------
        if result["preeclampsia_detected"]:
            st.error(f"⚠ {result['diagnosis']}")
        else:
            st.success(f"✓ {result['diagnosis']}")

        st.write("Detection Confidence:", f"{result['detection_confidence']:.2%}")
        st.write("Risk Level:", result["risk_level"])
        st.write("Risk Probability:", f"{result['risk_probability']:.2%}")

        # ---------------- GAUGE ----------------
        confidence_percent = result["detection_confidence"] * 100

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence_percent,
            title={'text': "Detection Confidence (%)"},
            gauge={'axis': {'range': [0, 100]}}
        ))

        st.plotly_chart(fig, use_container_width=True)

        # ---------------- PDF ----------------
        report_data = {
            "name": name,
            "id": pid,
            "age": age,
            "bmi": bmi,
            "systolic": systolic,
            "diastolic": diastolic,
            "mean_uta_pi": mean_uta_pi,
            "gravidity": gravidity,
            "sugar": sugar,  #Added here
            "diagnosis": result["diagnosis"],
            "confidence": f"{result['detection_confidence']:.2%}",
            "risk": result["risk_level"],
            "risk_prob": f"{result['risk_probability']:.2%}"
        }

        pdf_file = generate_detection_report(report_data)

        st.download_button(
            "📄 Download Clinical Report",
            pdf_file,
            file_name=f"{name}_Detection_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )



# --------------------------------------------------
# PDF GENERATION - PREDICTION REPORT
# --------------------------------------------------

def generate_prediction_report(data):

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    elements = []

    styles = getSampleStyleSheet()
    elements.append(Paragraph("Clinical Risk Prediction Report", styles["Heading1"]))
    elements.append(Spacer(1, 0.3 * inch))

    table_data = [
        ["Patient Name", data["name"]],
        ["Patient ID", data["id"]],
        ["Age", str(data["age"])],
        ["BMI", str(data["bmi"])],
        ["Systolic BP", str(data["systolic"])],
        ["Diastolic BP", str(data["diastolic"])],
        ["Mean UtA PI", str(data["mean_uta_pi"])],
	["Blood Sugar", str(data['sugar'])], 
        ["Gravidity", str(data["gravidity"])],
        ["Risk Level", data["risk"]],
        ["Risk Probability", data["risk_prob"]],
        ["Model Confidence", data["confidence"]],
    ]

    table = Table(table_data, colWidths=[2.5 * inch, 3 * inch])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ]))

    elements.append(table)
    doc.build(elements)

    buffer.seek(0)
    return buffer

# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

def prediction_page():

    top_navigation()
    st.markdown("## 📊 Risk Prediction")

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Patient Name")
        age = st.number_input("Age", 18, 50)
        bmi = st.number_input("BMI", 15.0, 45.0)

    with col2:
        pid = st.text_input("Patient ID")
        systolic = st.number_input("Systolic BP", 80, 200)
        diastolic = st.number_input("Diastolic BP", 50, 130)

    mean_uta_pi = st.number_input("Mean Uterine Artery PI", 0.5, 3.0)
    gravidity = st.number_input("Gravidity", 1, 10)

    if st.button("Predict Clinical Risk", use_container_width=True):

        patient_data = {
            "patient_name": name,
            "patient_id": pid,
            "age": age,
            "bmi": bmi,
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "mean_uta_pi": mean_uta_pi,
            "gravidity": gravidity
        }

        result = system.analyze_single_patient(patient_data)

        probability = result["risk_probability"] * 100

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            title={'text': "Risk Probability (%)"},
            gauge={'axis': {'range': [0, 100]}}
        ))

        st.plotly_chart(fig, use_container_width=True)
        st.write("Risk Level:", result["risk_level"])
        st.write("Confidence Level:", result["certainty_level"])

        # -------------------------
        # Generate Prediction PDF
        # -------------------------

        report_data = {
            "name": name,
            "id": pid,
            "age": age,
            "bmi": bmi,
            "systolic": systolic,
            "diastolic": diastolic,
            "mean_uta_pi": mean_uta_pi,
            "gravidity": gravidity,
            "risk": result["risk_level"],
            "risk_prob": f"{result['risk_probability']:.2%}",
            "confidence": result["certainty_level"]
        }

        pdf_file = generate_prediction_report(report_data)

        st.download_button(
            "📄 Download Risk Prediction Report",
            pdf_file,
            file_name=f"{name}_Prediction_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

# --------------------------------------------------
# BULK DETECTION PAGE (NEW - SAFE ADDITION)
# --------------------------------------------------

def bulk_detection_page():

    top_navigation()

    st.markdown("## 🏥 Bulk Preeclampsia Screening")

    st.info("Upload CSV file with patient data")

    uploaded_file = st.file_uploader(
        "Upload Patient CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.write("### Uploaded Data Preview")
        st.dataframe(df, use_container_width=True)

        if st.button("Run Bulk Analysis", use_container_width=True):

            results_df = system.analyze_bulk_patients(df)

            st.success("Bulk Analysis Completed")

            st.write("### Results")
            st.dataframe(results_df, use_container_width=True)

            # 📊 Quick Stats
            total = len(results_df)
            high_risk = len(results_df[results_df["risk_level"] == "High Risk"])
            low_risk = len(results_df[results_df["risk_level"] == "Low Risk"])

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Patients", total)
            col2.metric("High Risk", high_risk)
            col3.metric("Low Risk", low_risk)

            # Download Results
            csv = results_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "📥 Download Full Screening Report",
                csv,
                "Bulk_Preeclampsia_Report.csv",
                "text/csv",
                use_container_width=True
            )


# --------------------------------------------------
# ANALYTICS PAGE
# --------------------------------------------------

def analytics_page():

    top_navigation()
    st.markdown("## 📊 Clinical Analytics Dashboard")

    file_path = "patient_records.csv"

    if not os.path.exists(file_path):
        st.info("No patient records available yet.")
        return

    # Read only expected columns, skip corrupted rows
    expected_cols = ["Patient Name", "Patient ID", "Age", "BMI", "Systolic BP",
                     "Diastolic BP", "Mean UtA PI", "Gravidity", "Diagnosis",
                     "Risk Level", "Risk Probability", "Date"]

    df = pd.read_csv(file_path, on_bad_lines="skip")

    # Keep only rows that have a valid Risk Level
    valid_risk = ["High Risk", "Moderate Risk", "Low Risk", "Minimal Risk"]
    df = df[df["Risk Level"].isin(valid_risk)].reset_index(drop=True)

    # -----------------------------
    # FIXED RISK COUNTING
    # -----------------------------
    total_patients = len(df)

    high_risk = len(df[df["Risk Level"] == "High Risk"])
    moderate_risk = len(df[df["Risk Level"] == "Moderate Risk"])
    low_risk = len(df[df["Risk Level"] == "Low Risk"])
    minimal_risk = len(df[df["Risk Level"] == "Minimal Risk"])

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Patients Tested", total_patients)
    col2.metric("High Risk", high_risk)
    col3.metric("Moderate Risk", moderate_risk)
    col4.metric("Low Risk", low_risk)
    col5.metric("Minimal Risk", minimal_risk)

    # -----------------------------
    # Risk Distribution Pie Chart
    # -----------------------------
    st.markdown("### Risk Distribution")

    risk_counts = df["Risk Level"].value_counts()

    fig = px.pie(
        values=risk_counts.values,
        names=risk_counts.index,
        title="Risk Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)
# --------------------------------------------------
# BULK SCREENING PAGE
# --------------------------------------------------

# --------------------------------------------------
# BULK SCREENING PAGE
# --------------------------------------------------

def bulk_page():

    top_navigation()

    st.markdown("## 🏥 Bulk Screening")
    st.info("Upload CSV file for bulk preeclampsia screening")

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.write("Uploaded Data Preview:")
        st.dataframe(df)

        # Run button ONLY works if file uploaded
        if st.button("Run Bulk Screening", use_container_width=True):

            with st.spinner("Processing patient records... Please wait ⏳"):

                results = []

                for _, row in df.iterrows():

                    patient_data = {
                        "patient_name": row.get("Patient Name", ""),
                        "patient_id": row.get("Patient ID", ""),
                        "age": row.get("Age", 0),
                        "bmi": row.get("BMI", 0),
                        "systolic_bp": row.get("Systolic BP", 0),
                        "diastolic_bp": row.get("Diastolic BP", 0),
                        "mean_uta_pi": row.get("Mean UtA PI", 0),
                        "gravidity": row.get("Gravidity", 0),
                    }

                    result = system.analyze_single_patient(patient_data)

                    results.append({
                        "Patient Name": patient_data["patient_name"],
                        "Patient ID": patient_data["patient_id"],
                        "Diagnosis": result["diagnosis"],
                        "Risk Level": result["risk_level"],
                        "Risk Probability": result["risk_probability"]
                    })

                result_df = pd.DataFrame(results)

            # After spinner ends
            st.success("Bulk Screening Completed Successfully ✅")
            st.dataframe(result_df)

            # Download button
            csv = result_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "📥 Download Bulk Results",
                csv,
                file_name="bulk_screening_results.csv",
                mime="text/csv",
                use_container_width=True,
        key="bulk_download_btn"
            )            
        # --------------------------------------------------
            # 📊 ANALYTICS SECTION
            # --------------------------------------------------

            st.markdown("### 📈 Bulk Analytics Overview")

            # 1️⃣ Average Risk Gauge
            avg_risk = result_df["Risk Probability"].mean() * 100

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=avg_risk,
                title={'text': "Average Risk Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#1565C0"},
                    'steps': [
                        {'range': [0, 30], 'color': "#e8f5e9"},
                        {'range': [30, 60], 'color': "#fff8e1"},
                        {'range': [60, 100], 'color': "#ffebee"}
                    ],
                }
            ))

            st.plotly_chart(fig_gauge, use_container_width=True)

            # 2️⃣ Risk Distribution Pie Chart
            risk_counts = result_df["Risk Level"].value_counts()

            fig_pie = px.pie(
                names=risk_counts.index,
                values=risk_counts.values,
                title="Risk Level Distribution"
            )

            st.plotly_chart(fig_pie, use_container_width=True)

            # 3️⃣ Risk Probability Histogram
            fig_hist = px.histogram(
                result_df,
                x="Risk Probability",
                nbins=20,
                title="Risk Probability Distribution"
            )

            st.plotly_chart(fig_hist, use_container_width=True)

            # --------------------------------------------------
            # 📥 Download Results
            # --------------------------------------------------

            csv = result_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "📥 Download Bulk Results",
                csv,
                file_name="bulk_screening_results.csv",
                mime="text/csv",
                use_container_width=True
            )
# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
        # Initialize session storage for analytics
    if "all_results" not in st.session_state:
        st.session_state.all_results = []

    if not st.session_state.logged_in:
        login_page()
    else:
        if st.session_state.page == "dashboard":
            dashboard_page()
        elif st.session_state.page == "detection":
            detection_page()
        elif st.session_state.page == "prediction":
            prediction_page()
        elif st.session_state.page == "analytics":
            analytics_page()
        elif st.session_state.page == "bulk":
            bulk_page()

if __name__ == "__main__":
    main()