"""Write small SYNTHETIC upload samples with invented, HR-style column names and raw codes.

The headers and codes here are made up to exercise the importer. They are NOT the real
Tata Motors export format.   Run:  python -m src.make_samples
"""
import pandas as pd

from src.config import SAMPLE_DIR
from src.data_preprocessing import load_attendance

RAW_CODE = {"Pooja / Festival Vacation": "Festival Leave", "Sick Leave": "SL", "Casual Leave": "CL",
            "Earned Leave": "PL", "Emergency Leave": "Emergency", "Personal Leave": "Personal",
            "Unpaid Leave": "LWP", "Other Leave": "Special Leave",
            "Unapproved Absence": "Unauthorised Absence", "Reason Not Recorded": ""}
RAW_APPROVAL = {"Approved": "Approved", "Not Approved": "Rejected", "Pending Review": "Pending"}


def sample_register(employees: int = 60) -> pd.DataFrame:
    register = load_attendance()
    keep = sorted(register["employee_id"].unique())[:employees]
    return register[register["employee_id"].isin(keep)]


def leave_records(register: pd.DataFrame) -> pd.DataFrame:
    absent = register[register["attendance_status"] == "Absent"]
    spells = absent.drop_duplicates(["employee_id", "leave_start_date"])
    return pd.DataFrame({
        "Pers.No.": spells["employee_id"], "Employee Name": spells["employee_name"],
        "Org Unit": spells["department"], "Leave Type": spells["leave_category"].map(RAW_CODE),
        "From Date": spells["leave_start_date"].dt.strftime("%d/%m/%Y"),
        "To Date": spells["leave_end_date"].dt.strftime("%d/%m/%Y"),
        "Days": spells["leave_duration_days"].astype(int),
        "Status": spells["approval_status"].map(RAW_APPROVAL), "Remarks": spells["recorded_reason"]})


def daily_attendance(register: pd.DataFrame, employees: int = 25, days: int = 120) -> pd.DataFrame:
    keep = sorted(register["employee_id"].unique())[:employees]
    cutoff = register["date"].max() - pd.Timedelta(days=days)
    part = register[register["employee_id"].isin(keep) & (register["date"] > cutoff)].copy()
    out = pd.DataFrame({
        "Emp Code": part["employee_id"], "Emp Name": part["employee_name"], "Dept": part["department"],
        "Date": part["date"].dt.strftime("%d-%m-%Y"),
        "Att Status": part["attendance_status"].map({"Present": "P", "Absent": "A"}),
        "Leave Code": part["leave_category"].map(RAW_CODE).fillna("")})
    sundays = pd.DataFrame([(e, d) for e in keep for d in pd.date_range(cutoff + pd.Timedelta(days=1),
                            register["date"].max()) if d.dayofweek == 6], columns=["Emp Code", "d"])
    weekly_off = pd.DataFrame({"Emp Code": sundays["Emp Code"], "Emp Name": "", "Dept": "",
                               "Date": sundays["d"].dt.strftime("%d-%m-%Y"), "Att Status": "WO", "Leave Code": ""})
    return pd.concat([out, weekly_off]).sort_values(["Date", "Emp Code"]).reset_index(drop=True)


def main() -> None:
    SAMPLE_DIR.mkdir(exist_ok=True)
    register = sample_register()
    leave_records(register).to_csv(SAMPLE_DIR / "sample_leave_records.csv", index=False)
    roster = register.drop_duplicates("employee_id")
    pd.DataFrame({"Emp Code": roster["employee_id"], "Emp Name": roster["employee_name"],
                  "Department": roster["department"]}).to_csv(SAMPLE_DIR / "sample_employee_list.csv", index=False)
    daily_attendance(register).to_csv(SAMPLE_DIR / "sample_daily_attendance.csv", index=False)
    print("Samples written to", SAMPLE_DIR)


if __name__ == "__main__":
    main()
