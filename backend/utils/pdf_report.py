from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_prediction_pdf(prediction: dict, user: dict) -> BytesIO:
    """Create a downloadable PDF summary for a saved prediction record."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0d47a1"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#546e7a"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "SectionCustom",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0d47a1"),
        spaceBefore=10,
        spaceAfter=6,
    )

    elements = []
    elements.append(Paragraph("HealthSure — Health Insurance Prediction Report", title_style))
    elements.append(
        Paragraph(
            f"Report ID: {prediction.get('_id')} | Generated for: {user.get('full_name', 'User')}",
            subtitle_style,
        )
    )

    annual_inr = prediction.get("predicted_annual_inr", 0)
    monthly_inr = prediction.get("predicted_monthly_inr", 0)

    summary_data = [
        ["Estimated Annual Premium", f"INR {annual_inr:,.2f} / Year"],
        ["Estimated Monthly Premium", f"INR {monthly_inr:,.2f} / Month"],
        ["Indicative Risk Category", prediction.get("risk_assessment", {}).get("level", "N/A")],
        ["ML Model Used", prediction.get("model_name", "Trained Regression Model")],
    ]
    summary_table = Table(summary_data, colWidths=[7 * cm, 9 * cm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e3f2fd")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1a237e")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbdefb")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 12))

    elements.append(Paragraph("Applicant & Profile Details", section_style))
    inputs = prediction.get("inputs", {})
    details_data = [
        ["Age", str(inputs.get("age", "")), "Gender", str(inputs.get("gender", ""))],
        [
            "Height / Weight",
            f"{inputs.get('height_cm', '')} cm / {inputs.get('weight_kg', '')} kg",
            "BMI",
            f"{inputs.get('bmi', '')} ({inputs.get('bmi_category', '')})",
        ],
        [
            "Annual Income",
            f"INR {inputs.get('annual_income', 0):,.0f}",
            "Employment",
            str(inputs.get("employment_type", "")),
        ],
        [
            "Dependents / Children",
            f"{inputs.get('dependents_label', '')} / {inputs.get('children_label', '')}",
            "Marital Status",
            str(inputs.get("marital_status", "")),
        ],
        [
            "Smoking Status",
            str(inputs.get("smoking_status", "")),
            "Alcohol",
            str(inputs.get("alcohol", "")),
        ],
        [
            "Medical Condition",
            str(inputs.get("medical_condition", "")),
            "Exercise",
            str(inputs.get("exercise", "")),
        ],
        [
            "Medical History",
            str(inputs.get("medical_history", "")),
            "Region",
            str(inputs.get("region", "")).title(),
        ],
    ]
    details_table = Table(details_data, colWidths=[3.8 * cm, 4.2 * cm, 3.8 * cm, 4.2 * cm])
    details_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f5f7fa")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f5f7fa")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8dc")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(details_table)
    elements.append(Spacer(1, 16))

    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#616161"),
    )
    elements.append(
        Paragraph(
            "<b>Educational Disclaimer:</b> This estimated health insurance premium is calculated "
            "using a Machine Learning regression model trained on the Medical Cost Personal Dataset "
            "(features: age, sex, BMI, children, smoker, region). Additional financial, lifestyle, and "
            "medical fields are used solely for indicative risk assessment and profile context. This is "
            "not an official insurance quotation, medical diagnosis, or underwriting decision.",
            disclaimer_style,
        )
    )

    doc.build(elements)
    buffer.seek(0)
    return buffer
