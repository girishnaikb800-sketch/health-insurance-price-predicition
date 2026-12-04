# HealthSure — Health Insurance Price Prediction System Using Machine Learning

A full-stack web application built with **Flask**, **Neon PostgreSQL**, **Scikit-learn**, **Bootstrap 5**, and **Chart.js** to estimate health insurance premiums using trained Machine Learning regression models.

## Features
- **Public Landing Page**: Responsive healthcare UI with Home, About, Features, How It Works, Contact (stored in MongoDB), Login, and Get Started.
- **User Portal**:
  - Secure registration & login with Werkzeug password hashing (`generate_password_hash` / `check_password_hash`).
  - Interactive Dashboard with summary cards and Chart.js visualizations.
  - Multi-section Health Insurance Prediction Form with real-time BMI calculation & category indicator.
  - Prediction Result page with annual/monthly INR estimates, Premium Comparison Chart, indicative Risk Assessment, and downloadable PDF report (`reportlab`).
  - Prediction History (view, download PDF, delete) and editable User Profile.
- **Admin Portal**:
  - Separate Admin Login (`/admin/login`) with credentials configured via `.env` (never exposed in frontend JS).
  - Admin Dashboard with 5 interactive Chart.js analytics charts.
  - User Management (view details, activate/deactivate, delete), All Predictions, ML Performance metrics & Matplotlib/Seaborn plots, Dataset Management (retrain/upload CSV), Feedback management, CSV Reports export, and Settings.

## Machine Learning Pipeline (`ml/train_model.py`)
Trains **Random Forest Regressor** (primary prediction algorithm) on the Medical Cost Personal Dataset (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) using an 80% training / 20% testing split:
- Loads & explores dataset with Pandas
- Handles missing values and removes duplicate records
- Encodes categorical features (`OneHotEncoder`) and scales numeric features (`StandardScaler`) via `ColumnTransformer`
- Evaluates MAE, MSE, RMSE, and R² Score, and saves the trained pipeline with `joblib` to `ml/artifacts/best_model.joblib`

> **Important Note on Features & Disclaimers**:
> The ML model is trained strictly on the 6 dataset features (`age`, `sex`, `bmi`, `children`, `smoker`, `region`). Additional form fields (Annual Income, Employment Type, Dependents, Marital Status, Alcohol, Medical Conditions, Exercise Frequency, Medical History) are used for profile context and indicative risk assessment only. All predictions are educational ML-based estimates, not official insurance quotations or medical diagnoses.

## Project Structure
```
health-insurance-price-prediction/
├── env/
│   ├── .env.example
│   └── requirements.txt
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── db.py
│   ├── ml/
│   │   ├── fetch_dataset.py
│   │   ├── insurance.csv
│   │   └── train_model.py
│   └── utils/
│       ├── __init__.py
│       ├── pdf_report.py
│       └── risk.py
├── frontend/
│   ├── static/
│   └── templates/
└── README.md
```

## Setup & Run Instructions

1. **Prerequisites**:
   - Python 3.10+
   - Neon PostgreSQL database URL configured in `env/.env` (`DATABASE_URL`)

2. **Configure Environment**:
   ```bash
   copy env\.env.example env\.env
   ```
   Edit `env/.env` to set your `SECRET_KEY`, `MONGO_URI`, and `ADMIN_PASSWORD`.

3. **Install Dependencies**:
   ```bash
   pip install -r env/requirements.txt
   ```

4. **Train the Machine Learning Model**:
   *(Optional: run `python backend/ml/fetch_dataset.py` to download the public dataset, or use the bundled `backend/ml/insurance.csv`.)*
   ```bash
   python backend/ml/train_model.py
   ```

5. **Run the Application**:
   ```bash
   python backend/app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
   - User Login: `http://127.0.0.1:5000/login`
   - Admin Login: `http://127.0.0.1:5000/admin/login`
