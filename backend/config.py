import os
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
load_dotenv(os.path.join(PROJECT_ROOT, "env", ".env"))


class Config:
    """Application configuration loaded from environment variables."""

    BASE_DIR = BASE_DIR
    PROJECT_ROOT = PROJECT_ROOT
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

    DATABASE_URL = os.environ.get("DATABASE_URL", "")

    ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
    ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@healthsure.com")
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "ChangeMeAdmin123!")

    MODEL_DIR = os.path.join(BASE_DIR, "ml", "artifacts")
    MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
    METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")
    EDA_PATH = os.path.join(MODEL_DIR, "eda_summary.json")
    DATASET_PATH = os.path.join(BASE_DIR, "ml", "insurance.csv")

    USD_TO_INR_RATE = float(os.environ.get("USD_TO_INR_RATE", "83.5"))
