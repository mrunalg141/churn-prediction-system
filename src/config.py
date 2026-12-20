from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "telco_churn_clean.csv"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "churn_pipeline.joblib"
MODEL_PARAMS_PATH = MODELS_DIR / "model_params.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

APP_DIR = PROJECT_ROOT / "app"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_EVALUATION_SUMMARY_PATH = REPORTS_DIR / "model_evaluation_summary.md"
BUSINESS_INSIGHTS_PATH = REPORTS_DIR / "business_insights.md"
TESTS_DIR = PROJECT_ROOT / "tests"
VIDEO_DIR = PROJECT_ROOT / "video"
VIDEO_LINK_PATH = VIDEO_DIR / "VIDEO_LINK.md"

RANDOM_STATE = 42
TARGET_COL = "Churn"
ID_COL = "customerID"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]
CATEGORICAL_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

# Keep finite UI/API guardrails together so both entry points enforce the same limits.
PREDICTION_INPUT_RANGES = {
    "tenure": (0, 72),
    "MonthlyCharges": (0.0, 200.0),
    "TotalCharges": (0.0, 10000.0),
}
ALLOWED_CATEGORIES = {
    "gender": ("female", "male"),
    "Partner": ("yes", "no"),
    "Dependents": ("yes", "no"),
    "PhoneService": ("yes", "no"),
    "PaperlessBilling": ("yes", "no"),
    "MultipleLines": ("yes", "no", "no phone service"),
    "InternetService": ("dsl", "fiber optic", "no"),
    "OnlineSecurity": ("yes", "no", "no internet service"),
    "OnlineBackup": ("yes", "no", "no internet service"),
    "DeviceProtection": ("yes", "no", "no internet service"),
    "TechSupport": ("yes", "no", "no internet service"),
    "StreamingTV": ("yes", "no", "no internet service"),
    "StreamingMovies": ("yes", "no", "no internet service"),
    "Contract": ("month-to-month", "one year", "two year"),
    "PaymentMethod": (
        "electronic check",
        "mailed check",
        "bank transfer (automatic)",
        "credit card (automatic)",
    ),
}
RISK_BAND_THRESHOLDS = (0.33, 0.67)
