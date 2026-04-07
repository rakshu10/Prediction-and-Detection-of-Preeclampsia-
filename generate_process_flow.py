"""
Generate Process Flow Diagram as PDF for Clinical Preeclampsia Detection System
"""

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import inch, cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import io

# ─────────────────────────────────────────────
# COLOR PALETTE
# ─────────────────────────────────────────────
DARK_BLUE    = colors.HexColor("#0D47A1")
BLUE         = colors.HexColor("#1565C0")
LIGHT_BLUE   = colors.HexColor("#BBDEFB")
GREEN        = colors.HexColor("#1B5E20")
LIGHT_GREEN  = colors.HexColor("#C8E6C9")
RED          = colors.HexColor("#B71C1C")
LIGHT_RED    = colors.HexColor("#FFCDD2")
ORANGE       = colors.HexColor("#E65100")
LIGHT_ORANGE = colors.HexColor("#FFE0B2")
PURPLE       = colors.HexColor("#4A148C")
LIGHT_PURPLE = colors.HexColor("#E1BEE7")
TEAL         = colors.HexColor("#004D40")
LIGHT_TEAL   = colors.HexColor("#B2DFDB")
GREY         = colors.HexColor("#424242")
LIGHT_GREY   = colors.HexColor("#F5F5F5")
WHITE        = colors.white
YELLOW       = colors.HexColor("#F9A825")
LIGHT_YELLOW = colors.HexColor("#FFF9C4")


def build_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle("MainTitle",
        fontSize=20, fontName="Helvetica-Bold",
        textColor=WHITE, alignment=TA_CENTER, spaceAfter=4))

    styles.add(ParagraphStyle("SectionTitle",
        fontSize=13, fontName="Helvetica-Bold",
        textColor=WHITE, alignment=TA_CENTER, spaceAfter=2))

    styles.add(ParagraphStyle("StepTitle",
        fontSize=10, fontName="Helvetica-Bold",
        textColor=DARK_BLUE, alignment=TA_CENTER))

    styles.add(ParagraphStyle("StepBody",
        fontSize=8, fontName="Helvetica",
        textColor=GREY, alignment=TA_CENTER, leading=11))

    styles.add(ParagraphStyle("Arrow",
        fontSize=14, fontName="Helvetica-Bold",
        textColor=BLUE, alignment=TA_CENTER))

    styles.add(ParagraphStyle("DecisionText",
        fontSize=8, fontName="Helvetica-Bold",
        textColor=ORANGE, alignment=TA_CENTER))

    styles.add(ParagraphStyle("FooterText",
        fontSize=7, fontName="Helvetica",
        textColor=GREY, alignment=TA_CENTER))

    return styles


def header_table(styles, title, subtitle):
    data = [[Paragraph(title, styles["MainTitle"])],
            [Paragraph(subtitle, styles["SectionTitle"])]]
    t = Table(data, colWidths=[19*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), DARK_BLUE),
        ("ROUNDEDCORNERS", [8]),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
    ]))
    return t


def step_box(styles, number, title, lines, bg=LIGHT_BLUE, border=BLUE):
    body = "<br/>".join(lines)
    data = [
        [Paragraph(f"STEP {number}", styles["StepTitle"])],
        [Paragraph(title, styles["StepTitle"])],
        [Paragraph(body, styles["StepBody"])],
    ]
    t = Table(data, colWidths=[5.5*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), bg),
        ("BOX",           (0,0), (-1,-1), 1.5, border),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 4),
        ("RIGHTPADDING",  (0,0), (-1,-1), 4),
    ]))
    return t


def decision_box(styles, question, yes_label, no_label):
    data = [
        [Paragraph("◆ DECISION", styles["StepTitle"])],
        [Paragraph(question, styles["DecisionText"])],
        [Paragraph(f"YES → {yes_label}     NO → {no_label}", styles["StepBody"])],
    ]
    t = Table(data, colWidths=[8*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), LIGHT_YELLOW),
        ("BOX",           (0,0), (-1,-1), 1.5, YELLOW),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("RIGHTPADDING",  (0,0), (-1,-1), 6),
    ]))
    return t


def arrow(styles, label="▼"):
    return Paragraph(f"<b>{label}</b>", styles["Arrow"])


def section_banner(styles, text, bg=BLUE):
    data = [[Paragraph(text, styles["SectionTitle"])]]
    t = Table(data, colWidths=[19*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), bg),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    return t


def horizontal_flow(styles, steps):
    """Render steps side by side with arrows between them."""
    cells = []
    for i, (num, title, lines, bg, border) in enumerate(steps):
        cells.append(step_box(styles, num, title, lines, bg, border))
        if i < len(steps) - 1:
            cells.append(Paragraph("<b>  ►  </b>", styles["Arrow"]))

    col_widths = []
    for i in range(len(steps)):
        col_widths.append(5.6*cm)
        if i < len(steps) - 1:
            col_widths.append(1.0*cm)

    t = Table([cells], colWidths=col_widths)
    t.setStyle(TableStyle([
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ALIGN",  (0,0), (-1,-1), "CENTER"),
    ]))
    return t


def two_outcome_table(styles, left_title, left_lines, left_bg, left_border,
                                right_title, right_lines, right_bg, right_border):
    left_data  = [[Paragraph(left_title,  styles["StepTitle"])],
                  [Paragraph("<br/>".join(left_lines),  styles["StepBody"])]]
    right_data = [[Paragraph(right_title, styles["StepTitle"])],
                  [Paragraph("<br/>".join(right_lines), styles["StepBody"])]]

    lt = Table(left_data,  colWidths=[8*cm])
    lt.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), left_bg),
        ("BOX",        (0,0),(-1,-1), 1.5, left_border),
        ("TOPPADDING", (0,0),(-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LEFTPADDING",(0,0),(-1,-1),6),
        ("RIGHTPADDING",(0,0),(-1,-1),6),
    ]))

    rt = Table(right_data, colWidths=[8*cm])
    rt.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), right_bg),
        ("BOX",        (0,0),(-1,-1), 1.5, right_border),
        ("TOPPADDING", (0,0),(-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LEFTPADDING",(0,0),(-1,-1),6),
        ("RIGHTPADDING",(0,0),(-1,-1),6),
    ]))

    wrapper = Table([[lt, Paragraph("<b>  OR  </b>", styles["Arrow"]), rt]],
                    colWidths=[8*cm, 2*cm, 8*cm])
    wrapper.setStyle(TableStyle([
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("ALIGN", (0,0),(-1,-1),"CENTER"),
    ]))
    return wrapper


def generate_pdf(output_path):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=1*cm, rightMargin=1*cm,
        topMargin=1*cm,  bottomMargin=1*cm
    )

    styles = build_styles()
    elems  = []

    # ══════════════════════════════════════════
    # PAGE 1 — SYSTEM OVERVIEW FLOW
    # ══════════════════════════════════════════
    elems.append(header_table(styles,
        "🏥 Clinical Preeclampsia Detection System",
        "Complete Process Flow Diagram"))
    elems.append(Spacer(1, 0.3*cm))

    # ── Phase 1: Training ──
    elems.append(section_banner(styles, "⚙  PHASE 1 — MODEL TRAINING  (train_clinical_models.py)", TEAL))
    elems.append(Spacer(1, 0.2*cm))

    training_steps = [
        ("1", "Load Dataset",
         ["preeclampsia_dataset.csv", "assets/datasets/", "Pandas read_csv"],
         LIGHT_TEAL, TEAL),
        ("2", "Feature Selection",
         ["age, bmi", "systolic_bp, diastolic_bp", "mean_uta_pi, gravidity"],
         LIGHT_BLUE, BLUE),
        ("3", "Train/Test Split",
         ["train_test_split()", "80% Train / 20% Test", "Random state fixed"],
         LIGHT_PURPLE, PURPLE),
        ("4", "StandardScaler",
         ["Fit on train data", "Z-score normalisation", "μ=0, σ=1"],
         LIGHT_ORANGE, ORANGE),
    ]
    elems.append(horizontal_flow(styles, training_steps))
    elems.append(arrow(styles))

    training_steps2 = [
        ("5", "Random Forest",
         ["Detection Model", "Binary classifier", "predict_proba()"],
         LIGHT_GREEN, GREEN),
        ("6", "Gradient Boosting",
         ["Prediction Model", "Risk probability", "predict_proba()"],
         LIGHT_BLUE, BLUE),
        ("7", "Evaluate Models",
         ["Accuracy > 85%", "Detection & Prediction", "Validation metrics"],
         LIGHT_YELLOW, YELLOW),
        ("8", "Save Models",
         ["joblib.dump()", "detection_model.pkl", "prediction_model.pkl", "clinical_scaler.pkl"],
         LIGHT_TEAL, TEAL),
    ]
    elems.append(horizontal_flow(styles, training_steps2))
    elems.append(Spacer(1, 0.3*cm))

    # ── Phase 2: Application Startup ──
    elems.append(section_banner(styles, "🚀  PHASE 2 — APPLICATION STARTUP  (clinical_app.py)", PURPLE))
    elems.append(Spacer(1, 0.2*cm))

    startup_steps = [
        ("9",  "Streamlit Launch",
         ["streamlit run clinical_app.py", "st.set_page_config()", "Wide layout"],
         LIGHT_PURPLE, PURPLE),
        ("10", "Load ML System",
         ["@st.cache_resource", "ClinicalPreeclampsiaSystem()", "load_models()"],
         LIGHT_BLUE, BLUE),
        ("11", "Session State Init",
         ["logged_in = False", "page = 'dashboard'", "all_results = []"],
         LIGHT_ORANGE, ORANGE),
        ("12", "Login Page",
         ["Username: admin", "Password: password@123", "Credential validation"],
         LIGHT_RED, RED),
    ]
    elems.append(horizontal_flow(styles, startup_steps))
    elems.append(Spacer(1, 0.3*cm))

    # ── Phase 3: Dashboard ──
    elems.append(section_banner(styles, "🖥  PHASE 3 — DASHBOARD NAVIGATION", BLUE))
    elems.append(Spacer(1, 0.2*cm))

    dash_steps = [
        ("13", "Dashboard",
         ["Clinical Decision Dashboard", "4 navigation buttons", "Session routing"],
         LIGHT_BLUE, BLUE),
        ("14", "Detection Page",
         ["🩺 Single patient", "Enter clinical data", "Run Detection"],
         LIGHT_GREEN, GREEN),
        ("15", "Prediction Page",
         ["📊 Risk prediction", "Enter clinical data", "Predict Risk"],
         LIGHT_PURPLE, PURPLE),
        ("16", "Bulk Screening",
         ["🏥 Upload CSV", "Multiple patients", "Batch analysis"],
         LIGHT_ORANGE, ORANGE),
    ]
    elems.append(horizontal_flow(styles, dash_steps))
    elems.append(Spacer(1, 0.3*cm))

    # ── Phase 4: ML Inference ──
    elems.append(section_banner(styles, "🤖  PHASE 4 — ML INFERENCE PIPELINE  (clinical_preeclampsia_system.py)", TEAL))
    elems.append(Spacer(1, 0.2*cm))

    inference_steps = [
        ("17", "Input Features",
         ["age, bmi", "systolic_bp, diastolic_bp", "mean_uta_pi, gravidity"],
         LIGHT_TEAL, TEAL),
        ("18", "Feature Scaling",
         ["scaler.transform()", "StandardScaler applied", "Shape: (1, 6)"],
         LIGHT_BLUE, BLUE),
        ("19", "RF Detection",
         ["predict() → 0 or 1", "predict_proba()", "Confidence score"],
         LIGHT_GREEN, GREEN),
        ("20", "GB Risk Pred",
         ["predict_proba()[1]", "Risk probability", "0.0 → 1.0"],
         LIGHT_PURPLE, PURPLE),
    ]
    elems.append(horizontal_flow(styles, inference_steps))
    elems.append(arrow(styles))

    # Decision boxes
    elems.append(decision_box(styles,
        "Preeclampsia Detected?  (prediction == 1)",
        "Confirmed / Likely / Suspected",
        "No Preeclampsia"))
    elems.append(arrow(styles))

    elems.append(decision_box(styles,
        "Risk Probability Threshold",
        "≥0.7 High  |  0.4-0.7 Moderate",
        "0.2-0.4 Low  |  <0.2 Minimal"))
    elems.append(Spacer(1, 0.3*cm))

    # ── Phase 5: Output ──
    elems.append(section_banner(styles, "📤  PHASE 5 — OUTPUT & REPORTING", GREEN))
    elems.append(Spacer(1, 0.2*cm))

    output_steps = [
        ("21", "Display Results",
         ["Diagnosis label", "Confidence %", "Risk level"],
         LIGHT_GREEN, GREEN),
        ("22", "Gauge Chart",
         ["Plotly Indicator", "Confidence / Risk %", "Visual feedback"],
         LIGHT_BLUE, BLUE),
        ("23", "Save Record",
         ["patient_records.csv", "Append mode", "Timestamp added"],
         LIGHT_TEAL, TEAL),
        ("24", "PDF Report",
         ["ReportLab", "Detection / Prediction", "Download button"],
         LIGHT_PURPLE, PURPLE),
    ]
    elems.append(horizontal_flow(styles, output_steps))
    elems.append(Spacer(1, 0.3*cm))

    # ── Phase 6: Analytics ──
    elems.append(section_banner(styles, "📈  PHASE 6 — ANALYTICS DASHBOARD", ORANGE))
    elems.append(Spacer(1, 0.2*cm))

    analytics_steps = [
        ("25", "Read Records",
         ["patient_records.csv", "pd.read_csv()", "Historical data"],
         LIGHT_ORANGE, ORANGE),
        ("26", "Risk Counts",
         ["High / Moderate", "Low / Minimal", "Total patients"],
         LIGHT_RED, RED),
        ("27", "Pie Chart",
         ["Risk distribution", "Plotly Express", "px.pie()"],
         LIGHT_BLUE, BLUE),
        ("28", "Bulk Analytics",
         ["Avg risk gauge", "Histogram", "CSV download"],
         LIGHT_GREEN, GREEN),
    ]
    elems.append(horizontal_flow(styles, analytics_steps))
    elems.append(Spacer(1, 0.4*cm))

    # ── Footer ──
    elems.append(HRFlowable(width="100%", thickness=1, color=BLUE))
    elems.append(Spacer(1, 0.1*cm))
    footer_data = [[
        Paragraph("Detection Model: Random Forest Classifier  |  Prediction Model: Gradient Boosting Classifier", styles["FooterText"]),
        Paragraph("Features: age · bmi · systolic_bp · diastolic_bp · mean_uta_pi · gravidity", styles["FooterText"]),
        Paragraph("Clinical Preeclampsia Detection System  |  For Healthcare Professionals", styles["FooterText"]),
    ]]
    ft = Table(footer_data, colWidths=[6.5*cm, 6.5*cm, 6*cm])
    ft.setStyle(TableStyle([("ALIGN",(0,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
    elems.append(ft)

    doc.build(elems)
    print(f"✅ PDF saved → {output_path}")


if __name__ == "__main__":
    output = r"C:\Users\Rakshitha V B\Downloads\preclam\Process_Flow_Diagram.pdf"
    generate_pdf(output)
