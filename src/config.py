"""Shared paths and constants used by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "absenteeism_model.pkl"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

KAGGLE_CSV = DATA_DIR / "kaggle_dataset.csv"
SYNTHETIC_CSV = DATA_DIR / "synthetic_demo_data.csv"
PROCESSED_CSV = DATA_DIR / "processed_data.csv"

SYNTHETIC_LABEL = "SYNTHETIC DEMO"
KAGGLE_LABEL = "REAL PUBLIC DATA (UCI/Kaggle)"

LEAVE_CATEGORIES = [
    "Pooja / Festival Vacation",
    "Sick Leave",
    "Casual Leave",
    "Earned Leave",
    "Emergency Leave",
    "Personal Leave",
    "Unpaid Leave",
    "Other Leave",
    "Unapproved Absence",
    "Reason Not Recorded",
]
# These two describe an HR record status, so the model never tries to predict them.
STATUS_CATEGORIES = ["Unapproved Absence", "Reason Not Recorded"]
MODEL_CATEGORIES = [c for c in LEAVE_CATEGORIES if c not in STATUS_CATEGORIES]

ATTENDANCE_COLUMNS = [
    "date", "employee_id", "employee_name", "department", "attendance_status",
    "leave_category", "leave_start_date", "leave_end_date",
    "leave_duration_days", "recorded_reason", "approval_status", "data_source",
]

HOLIDAYS_CSV = DATA_DIR / "india_holidays.csv"
SAMPLE_DIR = ROOT / "sample_uploads"
UPLOAD_LABEL = "UPLOADED FILE (not verified)"

# Product name shown in the browser tab, sidebar and README. Change it here.
APP_NAME = "AbsenceIQ"
APP_TAGLINE = "Workforce attendance and leave analytics"
