import csv
import io
import json
import os
from datetime import datetime, timezone
from functools import wraps

import joblib
import pandas as pd
from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from config import Config
from db import Json, get_cursor, with_id_alias, with_id_aliases
from ml.train_model import train_and_save
from utils.pdf_report import generate_prediction_pdf
from utils.risk import assess_indicative_risk, validate_prediction_form

app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static",
)
app.config.from_object(Config)

_cached_model = None


def load_ml_model():
    """Load the trained joblib pipeline, training automatically if artifacts are missing."""
    global _cached_model
    if _cached_model is not None:
        return _cached_model
    if not os.path.exists(Config.MODEL_PATH):
        train_and_save(Config.DATASET_PATH)
    _cached_model = joblib.load(Config.MODEL_PATH)
    return _cached_model


def load_json_artifact(path: str, default=None):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default if default is not None else {}


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id") or session.get("role") != "user":
            flash("Please log in to access your dashboard.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)

    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id") or session.get("role") != "admin":
            flash("Admin authentication required.", "warning")
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)

    return decorated


def _current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    with get_cursor() as cur:
        cur.execute("SELECT * FROM users WHERE id = %s;", (int(uid),))
        return with_id_alias(cur.fetchone())


def _predict_with_model(cleaned: dict) -> tuple[float, float, str]:
    """
    Predict annual premium using ONLY the 6 features the ML model was trained on:
    age, sex, bmi, children, smoker, region.
    """
    model = load_ml_model()
    metrics = load_json_artifact(Config.METRICS_PATH, {})
    model_name = metrics.get("best_model", "Random Forest Regressor")

    sex_val = "male" if cleaned["gender"] == "Male" else "female"
    smoker_val = "yes" if cleaned["smoking_status"] == "Smoker" else "no"

    features_df = pd.DataFrame(
        [
            {
                "age": cleaned["age"],
                "sex": sex_val,
                "bmi": cleaned["bmi"],
                "children": min(cleaned["children"], 5),
                "smoker": smoker_val,
                "region": cleaned["region"],
            }
        ]
    )

    predicted_usd = float(model.predict(features_df)[0])
    predicted_usd = max(500.0, predicted_usd)
    annual_inr = round(predicted_usd * Config.USD_TO_INR_RATE, 2)
    monthly_inr = round(annual_inr / 12.0, 2)
    return annual_inr, monthly_inr, model_name


# ---------------------------------------------------------------------------
# Public Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("home.html", scroll_to="about")


@app.route("/features")
def features():
    return render_template("home.html", scroll_to="features")


@app.route("/how-it-works")
def how_it_works():
    return render_template("home.html", scroll_to="how-it-works")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        subject = request.form.get("subject", "General Inquiry").strip()
        message = request.form.get("message", "").strip()
        if not name or not email or not message:
            flash("Please fill in all required contact fields.", "danger")
            return redirect(url_for("index") + "#contact")

        with get_cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO feedback (name, email, subject, message, status, created_at)
                VALUES (%s, %s, %s, %s, 'new', %s);
                """,
                (name, email, subject, message, datetime.now(timezone.utc)),
            )
        flash("Thank you! Your message has been submitted to our team.", "success")
        return redirect(url_for("index") + "#contact")
    return redirect(url_for("index") + "#contact")


# ---------------------------------------------------------------------------
# Authentication Routes (User)
# ---------------------------------------------------------------------------


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id") and session.get("role") == "user":
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not all([full_name, email, phone, password, confirm_password]):
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("register.html")

        with get_cursor(commit=True) as cur:
            cur.execute("SELECT id FROM users WHERE email = %s;", (email,))
            if cur.fetchone():
                flash("An account with this email already exists.", "danger")
                return render_template("register.html")

            cur.execute(
                """
                INSERT INTO users (full_name, email, phone, password_hash, role, status, created_at)
                VALUES (%s, %s, %s, %s, 'user', 'active', %s);
                """,
                (
                    full_name,
                    email,
                    phone,
                    generate_password_hash(password),
                    datetime.now(timezone.utc),
                ),
            )
        flash("Registration successful! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id") and session.get("role") == "user":
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with get_cursor() as cur:
            cur.execute(
                "SELECT * FROM users WHERE email = %s AND role = 'user';",
                (email,),
            )
            user = cur.fetchone()

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "danger")
            return render_template("login.html")

        if user.get("status") != "active":
            flash("Your account has been deactivated. Contact support.", "danger")
            return render_template("login.html")

        session.clear()
        session["user_id"] = user["id"]
        session["user_name"] = user["full_name"]
        session["role"] = "user"
        flash(f"Welcome back, {user['full_name']}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not email or not new_password or new_password != confirm_password:
            flash("Please provide a valid email and matching passwords.", "danger")
            return render_template("forgot_password.html")

        if len(new_password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("forgot_password.html")

        with get_cursor(commit=True) as cur:
            cur.execute(
                "SELECT id FROM users WHERE email = %s AND role = 'user';",
                (email,),
            )
            user = cur.fetchone()
            if not user:
                flash("No user account found with that email.", "danger")
                return render_template("forgot_password.html")

            cur.execute(
                "UPDATE users SET password_hash = %s WHERE id = %s;",
                (generate_password_hash(new_password), user["id"]),
            )
        flash("Password updated! You can now log in.", "success")
        return redirect(url_for("login"))

    return render_template("forgot_password.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# User Dashboard & Prediction Routes
# ---------------------------------------------------------------------------


@app.route("/dashboard")
@login_required
def dashboard():
    user = _current_user()
    with get_cursor() as cur:
        cur.execute(
            "SELECT * FROM predictions WHERE user_id = %s ORDER BY created_at DESC;",
            (int(session["user_id"]),),
        )
        preds = with_id_aliases(cur.fetchall())

    total_predictions = len(preds)
    last_premium = preds[0]["predicted_annual_inr"] if preds else 0
    avg_premium = (
        round(sum(p["predicted_annual_inr"] for p in preds) / total_predictions, 2)
        if preds
        else 0
    )
    latest_risk = (
        preds[0]["risk_assessment"]["level"] if preds else "No Predictions Yet"
    )

    return render_template(
        "user/dashboard.html",
        user=user,
        total_predictions=total_predictions,
        last_premium=last_premium,
        avg_premium=avg_premium,
        latest_risk=latest_risk,
        recent_predictions=preds[:5],
    )


@app.route("/api/user/stats")
@login_required
def api_user_stats():
    with get_cursor() as cur:
        cur.execute(
            "SELECT * FROM predictions WHERE user_id = %s ORDER BY created_at ASC;",
            (int(session["user_id"]),),
        )
        preds = cur.fetchall()

    labels = [p["created_at"].strftime("%d %b %Y") for p in preds[-10:]]
    premiums = [p["predicted_annual_inr"] for p in preds[-10:]]

    risk_counts = {"Low Risk": 0, "Moderate Risk": 0, "High Risk": 0}
    for p in preds:
        lvl = p.get("risk_assessment", {}).get("level", "Low Risk")
        risk_counts[lvl] = risk_counts.get(lvl, 0) + 1

    return jsonify(
        {
            "trend_labels": labels,
            "trend_values": premiums,
            "risk_counts": risk_counts,
        }
    )


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    user = _current_user()
    if request.method == "POST":
        cleaned, errors = validate_prediction_form(request.form)
        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template("user/predict.html", user=user, form_data=request.form)

        annual_inr, monthly_inr, model_name = _predict_with_model(cleaned)
        risk = assess_indicative_risk(
            age=cleaned["age"],
            bmi=cleaned["bmi"],
            smoker=cleaned["smoking_status"],
            alcohol=cleaned["alcohol"],
            medical_condition=cleaned["medical_condition"],
            exercise=cleaned["exercise"],
            medical_history=cleaned["medical_history"],
        )

        comp_non_smoker = dict(cleaned, smoking_status="Non-Smoker")
        comp_smoker = dict(cleaned, smoking_status="Smoker")
        non_smoker_inr, _, _ = _predict_with_model(comp_non_smoker)
        smoker_inr, _, _ = _predict_with_model(comp_smoker)

        comparison = {
            "non_smoker_inr": non_smoker_inr,
            "smoker_inr": smoker_inr,
        }

        with get_cursor(commit=True) as cur:
            cur.execute(
                "SELECT id, inputs FROM predictions WHERE user_id = %s ORDER BY created_at DESC LIMIT 1;",
                (int(session["user_id"]),),
            )
            last_pred = cur.fetchone()
            if last_pred and last_pred.get("inputs") == cleaned:
                flash("Showing your existing prediction for these exact details.", "info")
                return redirect(url_for("prediction_result", pred_id=last_pred["id"]))

            cur.execute(
                """
                INSERT INTO predictions (
                    user_id, user_name, user_email, inputs,
                    predicted_annual_inr, predicted_monthly_inr,
                    comparison, model_name, risk_assessment, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    int(session["user_id"]),
                    user["full_name"],
                    user["email"],
                    Json(cleaned),
                    annual_inr,
                    monthly_inr,
                    Json(comparison),
                    model_name,
                    Json(risk),
                    datetime.now(timezone.utc),
                ),
            )
            new_id = cur.fetchone()["id"]
        return redirect(url_for("prediction_result", pred_id=new_id))

    return render_template("user/predict.html", user=user, form_data={})


@app.route("/prediction/<int:pred_id>")
@login_required
def prediction_result(pred_id):
    user = _current_user()
    with get_cursor() as cur:
        cur.execute(
            "SELECT * FROM predictions WHERE id = %s AND user_id = %s;",
            (pred_id, int(session["user_id"])),
        )
        pred = with_id_alias(cur.fetchone())

    if not pred:
        flash("Prediction record not found.", "danger")
        return redirect(url_for("history"))
    return render_template("user/result.html", user=user, prediction=pred)


@app.route("/prediction/<int:pred_id>/pdf")
@login_required
def download_prediction_pdf(pred_id):
    user = _current_user()
    with get_cursor() as cur:
        cur.execute(
            "SELECT * FROM predictions WHERE id = %s AND user_id = %s;",
            (pred_id, int(session["user_id"])),
        )
        pred = with_id_alias(cur.fetchone())

    if not pred:
        flash("Prediction record not found.", "danger")
        return redirect(url_for("history"))

    pdf_buffer = generate_prediction_pdf(pred, user)
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"health_insurance_prediction_{pred_id}.pdf",
        mimetype="application/pdf",
    )


@app.route("/history")
@login_required
def history():
    user = _current_user()
    with get_cursor() as cur:
        cur.execute(
            "SELECT * FROM predictions WHERE user_id = %s ORDER BY created_at DESC;",
            (int(session["user_id"]),),
        )
        preds = with_id_aliases(cur.fetchall())
    return render_template("user/history.html", user=user, predictions=preds)


@app.route("/history/<int:pred_id>/delete", methods=["POST"])
@login_required
def delete_prediction(pred_id):
    with get_cursor(commit=True) as cur:
        cur.execute(
            "DELETE FROM predictions WHERE id = %s AND user_id = %s;",
            (pred_id, int(session["user_id"])),
        )
    flash("Prediction record deleted.", "info")
    return redirect(url_for("history"))


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    user = _current_user()
    if request.method == "POST":
        action = request.form.get("action", "update_profile")
        if action == "update_profile":
            full_name = request.form.get("full_name", "").strip()
            phone = request.form.get("phone", "").strip()
            age_raw = request.form.get("age", "").strip()
            gender = request.form.get("gender", "").strip() or None
            age = int(age_raw) if age_raw.isdigit() else None

            if not full_name or not phone:
                flash("Full name and phone number are required.", "danger")
            else:
                with get_cursor(commit=True) as cur:
                    cur.execute(
                        """
                        UPDATE users
                        SET full_name = %s, phone = %s, age = %s, gender = %s
                        WHERE id = %s;
                        """,
                        (full_name, phone, age, gender, user["id"]),
                    )
                session["user_name"] = full_name
                flash("Profile updated successfully.", "success")
            return redirect(url_for("profile"))

        elif action == "change_password":
            current_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")

            if not check_password_hash(user["password_hash"], current_pw):
                flash("Current password is incorrect.", "danger")
            elif len(new_pw) < 6 or new_pw != confirm_pw:
                flash("New passwords must match and be at least 6 characters.", "danger")
            else:
                with get_cursor(commit=True) as cur:
                    cur.execute(
                        "UPDATE users SET password_hash = %s WHERE id = %s;",
                        (generate_password_hash(new_pw), user["id"]),
                    )
                flash("Password changed successfully.", "success")
            return redirect(url_for("profile"))

    return render_template("user/profile.html", user=user)


@app.route("/insurance-info")
@login_required
def insurance_info():
    user = _current_user()
    return render_template("user/insurance_info.html", user=user)


# ---------------------------------------------------------------------------
# Admin Routes
# ---------------------------------------------------------------------------


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if session.get("user_id") and session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        identifier = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        with get_cursor() as cur:
            cur.execute(
                """
                SELECT * FROM users
                WHERE role = 'admin' AND (LOWER(username) = %s OR LOWER(email) = %s);
                """,
                (identifier, identifier),
            )
            admin = cur.fetchone()

        if not admin or not check_password_hash(admin["password_hash"], password):
            flash("Invalid admin credentials.", "danger")
            return render_template("admin/login.html")

        session.clear()
        session["user_id"] = admin["id"]
        session["user_name"] = admin.get("full_name", "Admin")
        session["role"] = "admin"
        flash("Signed in to Admin Dashboard.", "success")
        return redirect(url_for("admin_dashboard"))

    return render_template("admin/login.html")


@app.route("/admin/logout")
def admin_logout():
    session.clear()
    flash("Admin logged out.", "info")
    return redirect(url_for("admin_login"))


@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    with get_cursor() as cur:
        cur.execute("SELECT COUNT(*) AS cnt FROM users WHERE role = 'user';")
        total_users = cur.fetchone()["cnt"]

        cur.execute("SELECT COUNT(*) AS cnt FROM users WHERE role = 'user' AND status = 'active';")
        active_users = cur.fetchone()["cnt"]

        cur.execute("SELECT COUNT(*) AS cnt, COALESCE(AVG(predicted_annual_inr), 0) AS avg_prem FROM predictions;")
        pred_stats = cur.fetchone()
        total_predictions = pred_stats["cnt"]
        avg_premium = round(float(pred_stats["avg_prem"]), 2)

        cur.execute("SELECT * FROM predictions ORDER BY created_at DESC LIMIT 5;")
        recent_predictions = with_id_aliases(cur.fetchall())

    metrics = load_json_artifact(Config.METRICS_PATH, {})
    eda = load_json_artifact(Config.EDA_PATH, {})

    return render_template(
        "admin/dashboard.html",
        total_users=total_users,
        active_users=active_users,
        total_predictions=total_predictions,
        avg_premium=avg_premium,
        recent_predictions=recent_predictions,
        metrics=metrics,
        eda=eda,
    )


@app.route("/api/admin/stats")
@admin_required
def api_admin_stats():
    with get_cursor() as cur:
        cur.execute("SELECT * FROM predictions ORDER BY created_at ASC;")
        preds = cur.fetchall()
        cur.execute("SELECT created_at FROM users WHERE role = 'user' ORDER BY created_at ASC;")
        users = cur.fetchall()

    monthly_preds = {}
    smoker_counts = {"Smoker": 0, "Non-Smoker": 0}
    age_groups = {"18-29": 0, "30-44": 0, "45-59": 0, "60+": 0}
    premium_buckets = {"< ₹10k": 0, "₹10k–₹25k": 0, "₹25k–₹50k": 0, "₹50k+": 0}

    for p in preds:
        m_key = p["created_at"].strftime("%b %Y")
        monthly_preds[m_key] = monthly_preds.get(m_key, 0) + 1

        inp = p.get("inputs", {})
        sm = inp.get("smoking_status", "Non-Smoker")
        smoker_counts[sm] = smoker_counts.get(sm, 0) + 1

        age = inp.get("age", 30)
        if age < 30:
            age_groups["18-29"] += 1
        elif age < 45:
            age_groups["30-44"] += 1
        elif age < 60:
            age_groups["45-59"] += 1
        else:
            age_groups["60+"] += 1

        prem = p.get("predicted_annual_inr", 0)
        if prem < 10000:
            premium_buckets["< ₹10k"] += 1
        elif prem < 25000:
            premium_buckets["₹10k–₹25k"] += 1
        elif prem < 50000:
            premium_buckets["₹25k–₹50k"] += 1
        else:
            premium_buckets["₹50k+"] += 1

    monthly_users = {}
    for u in users:
        m_key = u["created_at"].strftime("%b %Y")
        monthly_users[m_key] = monthly_users.get(m_key, 0) + 1

    return jsonify(
        {
            "monthly_predictions": monthly_preds,
            "smoker_counts": smoker_counts,
            "age_groups": age_groups,
            "premium_buckets": premium_buckets,
            "monthly_users": monthly_users,
        }
    )


@app.route("/admin/users")
@admin_required
def admin_users():
    with get_cursor() as cur:
        cur.execute("SELECT * FROM users WHERE role = 'user' ORDER BY created_at DESC;")
        users = with_id_aliases(cur.fetchall())
    return render_template("admin/users.html", users=users)


@app.route("/admin/users/<int:user_id>/toggle", methods=["POST"])
@admin_required
def admin_toggle_user(user_id):
    with get_cursor(commit=True) as cur:
        cur.execute("SELECT id, status FROM users WHERE id = %s AND role = 'user';", (user_id,))
        user = cur.fetchone()
        if user:
            new_status = "inactive" if user["status"] == "active" else "active"
            cur.execute("UPDATE users SET status = %s WHERE id = %s;", (new_status, user_id))
            flash(f"User status updated to {new_status}.", "success")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def admin_delete_user(user_id):
    with get_cursor(commit=True) as cur:
        cur.execute("DELETE FROM users WHERE id = %s AND role = 'user';", (user_id,))
    flash("User and their prediction history deleted.", "info")
    return redirect(url_for("admin_users"))


@app.route("/admin/predictions")
@admin_required
def admin_predictions():
    with get_cursor() as cur:
        cur.execute("SELECT * FROM predictions ORDER BY created_at DESC;")
        preds = with_id_aliases(cur.fetchall())

    seen = set()
    duplicate_count = 0
    for p in preds:
        key = (p["user_id"], json.dumps(p.get("inputs", {}), sort_keys=True))
        if key in seen:
            p["is_duplicate"] = True
            duplicate_count += 1
        else:
            p["is_duplicate"] = False
            seen.add(key)

    return render_template(
        "admin/predictions.html",
        predictions=preds,
        duplicate_count=duplicate_count,
    )


@app.route("/admin/predictions/deduplicate", methods=["POST"])
@admin_required
def admin_deduplicate_predictions():
    with get_cursor(commit=True) as cur:
        cur.execute("SELECT id, user_id, inputs FROM predictions ORDER BY created_at DESC;")
        preds = cur.fetchall()
        seen = set()
        dup_ids = []
        for p in preds:
            key = (p["user_id"], json.dumps(p.get("inputs", {}), sort_keys=True))
            if key in seen:
                dup_ids.append(p["id"])
            else:
                seen.add(key)
        for did in dup_ids:
            cur.execute("DELETE FROM predictions WHERE id = %s;", (did,))

    flash(f"Removed {len(dup_ids)} duplicate prediction(s).", "success")
    return redirect(url_for("admin_predictions"))


@app.route("/admin/predictions/<int:pred_id>/delete", methods=["POST"])
@admin_required
def admin_delete_prediction(pred_id):
    with get_cursor(commit=True) as cur:
        cur.execute("DELETE FROM predictions WHERE id = %s;", (pred_id,))
    flash("Prediction record deleted.", "info")
    return redirect(url_for("admin_predictions"))


@app.route("/admin/ml-performance")
@admin_required
def admin_ml_performance():
    metrics = load_json_artifact(Config.METRICS_PATH, {})
    return render_template("admin/ml_performance.html", metrics=metrics)


@app.route("/admin/dataset", methods=["GET", "POST"])
@admin_required
def admin_dataset():
    global _cached_model
    if request.method == "POST":
        action = request.form.get("action")
        if action == "retrain":
            train_and_save(Config.DATASET_PATH)
            _cached_model = None
            flash("Random Forest model retrained successfully.", "success")
            return redirect(url_for("admin_dataset"))
        elif action == "upload" and "dataset_file" in request.files:
            file = request.files["dataset_file"]
            if file and file.filename.endswith(".csv"):
                file.save(Config.DATASET_PATH)
                train_and_save(Config.DATASET_PATH)
                _cached_model = None
                flash("Dataset uploaded and Random Forest model retrained!", "success")
            else:
                flash("Please upload a valid .csv file.", "danger")
            return redirect(url_for("admin_dataset"))

    eda = load_json_artifact(Config.EDA_PATH, {})
    return render_template("admin/dataset.html", eda=eda)


@app.route("/admin/feedback")
@admin_required
def admin_feedback():
    with get_cursor() as cur:
        cur.execute("SELECT * FROM feedback ORDER BY created_at DESC;")
        items = with_id_aliases(cur.fetchall())
    return render_template("admin/feedback.html", feedback_list=items)


@app.route("/admin/feedback/<int:fb_id>/resolve", methods=["POST"])
@admin_required
def admin_resolve_feedback(fb_id):
    with get_cursor(commit=True) as cur:
        cur.execute("UPDATE feedback SET status = 'resolved' WHERE id = %s;", (fb_id,))
    flash("Feedback marked as resolved.", "success")
    return redirect(url_for("admin_feedback"))


@app.route("/admin/reports")
@admin_required
def admin_reports():
    with get_cursor() as cur:
        cur.execute("SELECT COUNT(*) AS cnt FROM users WHERE role = 'user';")
        total_users = cur.fetchone()["cnt"]
        cur.execute("SELECT COUNT(*) AS cnt FROM predictions;")
        total_preds = cur.fetchone()["cnt"]
    metrics = load_json_artifact(Config.METRICS_PATH, {})
    return render_template(
        "admin/reports.html",
        total_users=total_users,
        total_preds=total_preds,
        metrics=metrics,
    )


@app.route("/admin/reports/export-csv")
@admin_required
def admin_export_csv():
    with get_cursor() as cur:
        cur.execute("SELECT * FROM predictions ORDER BY created_at DESC;")
        preds = cur.fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Prediction ID",
            "User Name",
            "User Email",
            "Date",
            "Age",
            "Gender",
            "BMI",
            "Annual Income (INR)",
            "Dependents",
            "Smoking Status",
            "Risk Level",
            "Predicted Annual Premium (INR)",
        ]
    )
    for p in preds:
        inp = p.get("inputs", {})
        writer.writerow(
            [
                str(p["id"]),
                p.get("user_name", ""),
                p.get("user_email", ""),
                p["created_at"].strftime("%Y-%m-%d %H:%M"),
                inp.get("age", ""),
                inp.get("gender", ""),
                inp.get("bmi", ""),
                inp.get("annual_income", ""),
                inp.get("dependents_label", ""),
                inp.get("smoking_status", ""),
                p.get("risk_assessment", {}).get("level", ""),
                p.get("predicted_annual_inr", ""),
            ]
        )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions_report.csv"},
    )


@app.route("/admin/settings", methods=["GET", "POST"])
@admin_required
def admin_settings():
    admin = _current_user()
    if request.method == "POST":
        current_pw = request.form.get("current_password", "")
        new_pw = request.form.get("new_password", "")
        confirm_pw = request.form.get("confirm_password", "")
        if not check_password_hash(admin["password_hash"], current_pw):
            flash("Current password is incorrect.", "danger")
        elif len(new_pw) < 6 or new_pw != confirm_pw:
            flash("New passwords must match and be at least 6 characters.", "danger")
        else:
            with get_cursor(commit=True) as cur:
                cur.execute(
                    "UPDATE users SET password_hash = %s WHERE id = %s;",
                    (generate_password_hash(new_pw), admin["id"]),
                )
            flash("Admin password updated.", "success")
        return redirect(url_for("admin_settings"))

    return render_template("admin/settings.html", admin=admin)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=Config.DEBUG, host="0.0.0.0", port=port)
