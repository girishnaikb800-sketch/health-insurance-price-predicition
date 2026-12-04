"""
BMI calculation, input validation, and indicative risk assessment helpers.
Note: Risk assessment is an educational indicator based on user inputs,
NOT a medically validated diagnosis or underwriting decision.
"""


def calculate_bmi(height_cm: float, weight_kg: float) -> tuple[float, str]:
    height_m = height_cm / 100.0
    bmi = round(weight_kg / (height_m ** 2), 2)
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25.0:
        category = "Normal"
    elif bmi < 30.0:
        category = "Overweight"
    else:
        category = "Obese"
    return bmi, category


def assess_indicative_risk(
    age: int,
    bmi: float,
    smoker: str,
    alcohol: str,
    medical_condition: str,
    exercise: str,
    medical_history: str,
) -> dict:
    score = 0
    factors = []

    if age >= 55:
        score += 3
        factors.append("Age 55 or above")
    elif age >= 40:
        score += 2
        factors.append("Age 40–54")
    elif age >= 30:
        score += 1

    if bmi >= 30.0:
        score += 3
        factors.append("BMI in Obese range")
    elif bmi >= 25.0:
        score += 1
        factors.append("BMI in Overweight range")
    elif bmi < 18.5:
        score += 1
        factors.append("BMI in Underweight range")

    if smoker.lower() == "smoker":
        score += 4
        factors.append("Active smoker")

    if alcohol == "Frequently":
        score += 2
        factors.append("Frequent alcohol consumption")
    elif alcohol == "Occasionally":
        score += 1

    if medical_condition in ("Heart Disease", "Multiple Conditions"):
        score += 4
        factors.append(f"Reported condition: {medical_condition}")
    elif medical_condition in ("Diabetes", "Blood Pressure", "Asthma"):
        score += 2
        factors.append(f"Reported condition: {medical_condition}")

    if exercise == "Never":
        score += 2
        factors.append("Sedentary exercise habit")
    elif exercise == "Occasionally":
        score += 1

    if medical_history in ("Chronic Disease", "Previous Surgery"):
        score += 2
        factors.append(f"Medical history: {medical_history}")

    if score >= 7:
        level = "High Risk"
        badge = "danger"
        icon = "fa-triangle-exclamation"
    elif score >= 4:
        level = "Moderate Risk"
        badge = "warning"
        icon = "fa-circle-exclamation"
    else:
        level = "Low Risk"
        badge = "success"
        icon = "fa-shield-heart"

    return {
        "level": level,
        "badge": badge,
        "icon": icon,
        "score": score,
        "factors": factors if factors else ["No major risk indicators reported"],
        "disclaimer": (
            "This indicative risk assessment is generated from self-reported inputs for "
            "educational purposes only and is not a medically validated diagnosis."
        ),
    }


def validate_prediction_form(form_data: dict) -> tuple[dict | None, list[str]]:
    errors = []

    def _int_field(name, min_v, max_v, label):
        raw = form_data.get(name, "").strip()
        try:
            val = int(raw)
        except ValueError:
            errors.append(f"{label} must be a valid integer.")
            return None
        if val < min_v or val > max_v:
            errors.append(f"{label} must be between {min_v} and {max_v}.")
            return None
        return val

    def _float_field(name, min_v, max_v, label):
        raw = form_data.get(name, "").strip()
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{label} must be a valid number.")
            return None
        if val < min_v or val > max_v:
            errors.append(f"{label} must be between {min_v} and {max_v}.")
            return None
        return val

    age = _int_field("age", 18, 100, "Age")
    height_cm = _float_field("height_cm", 100, 250, "Height (cm)")
    weight_kg = _float_field("weight_kg", 25, 300, "Weight (kg)")
    annual_income = _float_field("annual_income", 0, 100000000, "Annual Income")

    gender = form_data.get("gender", "").strip()
    if gender not in ("Male", "Female", "Other"):
        errors.append("Please select a valid gender.")

    employment_type = form_data.get("employment_type", "").strip()
    if employment_type not in ("Salaried", "Self-Employed", "Business", "Unemployed"):
        errors.append("Please select a valid employment type.")

    dependents_raw = form_data.get("dependents", "0").strip()
    dependents = 5 if dependents_raw == "5+" else _int_field("dependents", 0, 10, "Dependents")

    marital_status = form_data.get("marital_status", "").strip()
    if marital_status not in ("Single", "Married", "Divorced", "Widowed"):
        errors.append("Please select a valid marital status.")

    children_raw = form_data.get("children", "0").strip()
    children = 4 if children_raw == "4+" else _int_field("children", 0, 10, "Children")

    smoking_status = form_data.get("smoking_status", "").strip()
    if smoking_status not in ("Smoker", "Non-Smoker"):
        errors.append("Please select smoking status.")

    alcohol = form_data.get("alcohol", "").strip()
    if alcohol not in ("Never", "Occasionally", "Frequently"):
        errors.append("Please select alcohol consumption.")

    medical_condition = form_data.get("medical_condition", "").strip()
    if medical_condition not in (
        "None",
        "Diabetes",
        "Blood Pressure",
        "Heart Disease",
        "Asthma",
        "Multiple Conditions",
    ):
        errors.append("Please select an existing medical condition option.")

    exercise = form_data.get("exercise", "").strip()
    if exercise not in ("Daily", "3-4 Times a Week", "Occasionally", "Never"):
        errors.append("Please select exercise frequency.")

    medical_history = form_data.get("medical_history", "").strip()
    if medical_history not in (
        "No Major Medical History",
        "Previous Surgery",
        "Chronic Disease",
        "Other",
    ):
        errors.append("Please select medical history.")

    region = form_data.get("region", "southeast").strip()
    if region not in ("northeast", "northwest", "southeast", "southwest"):
        region = "southeast"

    if errors:
        return None, errors

    bmi, bmi_category = calculate_bmi(height_cm, weight_kg)

    cleaned = {
        "age": age,
        "gender": gender,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "bmi_category": bmi_category,
        "annual_income": annual_income,
        "employment_type": employment_type,
        "dependents": dependents,
        "dependents_label": dependents_raw,
        "marital_status": marital_status,
        "children": children,
        "children_label": children_raw,
        "smoking_status": smoking_status,
        "alcohol": alcohol,
        "medical_condition": medical_condition,
        "exercise": exercise,
        "medical_history": medical_history,
        "region": region,
    }
    return cleaned, []
