"""Load, validate and clean both datasets.

Run:  python -m src.data_preprocessing
"""
import pandas as pd

from src import synthetic_data
from src.config import (ATTENDANCE_COLUMNS, KAGGLE_CSV, KAGGLE_LABEL,
                        LEAVE_CATEGORIES, PROCESSED_CSV, SYNTHETIC_CSV)

# Official code list of the "Absenteeism at work" dataset. 1-21 are ICD chapters.
REASON_CODES = {
    0: "Not defined in the dataset documentation",
    1: "Infectious and parasitic diseases", 2: "Neoplasms",
    3: "Blood and immune diseases", 4: "Endocrine and metabolic diseases",
    5: "Mental and behavioural disorders", 6: "Nervous system diseases",
    7: "Eye diseases", 8: "Ear diseases", 9: "Circulatory diseases",
    10: "Respiratory diseases", 11: "Digestive diseases", 12: "Skin diseases",
    13: "Musculoskeletal diseases", 14: "Genitourinary diseases",
    15: "Pregnancy and childbirth", 16: "Perinatal conditions",
    17: "Congenital conditions", 18: "Symptoms and abnormal findings",
    19: "Injury and poisoning", 20: "External causes",
    21: "Factors influencing health status", 22: "Patient follow-up",
    23: "Medical consultation", 24: "Blood donation", 25: "Laboratory examination",
    26: "Unjustified absence", 27: "Physiotherapy", 28: "Dental consultation",
}

KAGGLE_REQUIRED = ["ID", "Reason for absence", "Month of absence",
                   "Day of the week", "Seasons", "Absenteeism time in hours"]


def map_reason_code(code: int) -> str:
    """Map a dataset reason code to an HR category, only where the data supports it."""
    if 1 <= code <= 21 or code in (22, 23, 25, 27, 28):
        return "Sick Leave"            # medical reason recorded
    if code == 24:
        return "Other Leave"           # blood donation
    if code == 26:
        return "Unapproved Absence"    # "unjustified absence"
    return "Reason Not Recorded"


def reason_group(code: int) -> str:
    """Finer grouping used for the model experiment on the real data."""
    if 1 <= code <= 21:
        return "Diagnosed illness (ICD)"
    if code in (22, 23, 25, 27, 28):
        return "Medical appointment / therapy"
    if code == 26:
        return "Unjustified absence"
    return "Other / undefined"


def load_kaggle(path=KAGGLE_CSV) -> pd.DataFrame:
    """Read the raw file. Works with the comma (Kaggle) or semicolon (UCI) version."""
    found = next((p for p in (path, path.with_suffix(".xlsx"), path.with_suffix(".xls")) if p.exists()), None)
    if found is None:
        raise FileNotFoundError(
            f"{path} not found. Download Absenteeism_at_work (CSV or Excel) from "
            "https://www.kaggle.com/datasets/whenamancodes/employee-absenteeism-at-work "
            "or the UCI repository and save it as data/kaggle_dataset.csv (or .xls / .xlsx).")
    if found.suffix in (".xls", ".xlsx"):
        frame = pd.read_excel(found)
    else:
        frame = pd.read_csv(found, sep=None, engine="python")
    frame.columns = frame.columns.str.strip()
    missing = [c for c in KAGGLE_REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"Kaggle file is missing columns: {missing}")
    return frame


def clean_kaggle(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned records and a log of exactly what was changed."""
    log = {"raw_rows": len(raw), "missing_values": int(raw.isna().sum().sum()),
           "exact_duplicates": int(raw.duplicated().sum())}
    frame = raw.dropna(subset=KAGGLE_REQUIRED).drop_duplicates().copy()
    frame[KAGGLE_REQUIRED] = frame[KAGGLE_REQUIRED].astype(int)

    # A row with 0 hours is not an absence event.
    log["zero_hour_rows_removed"] = int((frame["Absenteeism time in hours"] <= 0).sum())
    frame = frame[frame["Absenteeism time in hours"] > 0].copy()

    log["unknown_month_rows"] = int((~frame["Month of absence"].between(1, 12)).sum())
    frame = frame[frame["Month of absence"].between(1, 12)].copy()

    code = frame["Reason for absence"]
    frame["reason_description"] = code.map(REASON_CODES)
    frame["leave_category"] = code.map(map_reason_code)
    frame["reason_group"] = code.map(reason_group)
    frame["data_source"] = KAGGLE_LABEL
    log["clean_rows"] = len(frame)
    return frame.reset_index(drop=True), log


def validate_attendance(frame: pd.DataFrame) -> pd.DataFrame:
    """Check and tidy a daily attendance register (demo file or HR upload)."""
    frame = frame.copy()
    frame.columns = frame.columns.str.strip().str.lower()
    missing = [c for c in ATTENDANCE_COLUMNS if c not in frame.columns and c != "data_source"]
    if missing:
        raise ValueError(f"Attendance file is missing columns: {', '.join(missing)}")
    if "data_source" not in frame.columns:
        frame["data_source"] = "UPLOADED FILE (not verified)"

    text_columns = ["employee_id", "employee_name", "department", "attendance_status",
                    "leave_category", "recorded_reason", "approval_status", "data_source"]
    for column in text_columns:
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    for column in ["date", "leave_start_date", "leave_end_date"]:
        frame[column] = pd.to_datetime(frame[column], errors="coerce", format="mixed")
    frame["leave_duration_days"] = pd.to_numeric(frame["leave_duration_days"], errors="coerce")

    if frame.empty:
        raise ValueError("The attendance file has no rows.")
    if frame["date"].isna().any():
        raise ValueError("Some rows have a missing or unreadable date (use YYYY-MM-DD).")
    if (frame["employee_id"] == "").any():
        raise ValueError("Some rows have no employee_id.")
    frame["date"] = frame["date"].dt.normalize()

    frame["attendance_status"] = frame["attendance_status"].str.title()
    bad = sorted(set(frame["attendance_status"]) - {"Present", "Absent"})
    if bad:
        raise ValueError(f"attendance_status must be Present or Absent, found: {bad}")

    absent = frame["attendance_status"] == "Absent"
    # Never guess a reason: a blank category on an absence stays "not recorded".
    frame.loc[absent & (frame["leave_category"] == ""), "leave_category"] = "Reason Not Recorded"
    frame.loc[~absent, ["leave_category", "recorded_reason", "approval_status"]] = ""
    unknown = sorted(set(frame.loc[absent, "leave_category"]) - set(LEAVE_CATEGORIES))
    if unknown:
        raise ValueError(f"Unknown leave_category values: {unknown}. Allowed: {LEAVE_CATEGORIES}")

    frame = frame.drop_duplicates()
    if frame.duplicated(["date", "employee_id"]).any():
        raise ValueError("The same employee has conflicting rows on the same date.")
    return frame[ATTENDANCE_COLUMNS].sort_values(["date", "employee_id"]).reset_index(drop=True)


def load_attendance(path=SYNTHETIC_CSV) -> pd.DataFrame:
    if not path.exists():
        synthetic_data.main()
    return validate_attendance(pd.read_csv(path))


def main() -> None:
    clean, log = clean_kaggle(load_kaggle())
    clean.to_csv(PROCESSED_CSV, index=False)
    print("Cleaning log:", log)
    print(clean["leave_category"].value_counts().to_string())
    print(clean["reason_group"].value_counts().to_string())


if __name__ == "__main__":
    main()
