"""Create the SYNTHETIC demonstration attendance register.

Every employee, date and leave record produced here is invented by a random
generator. None of it describes Tata Motors or any real person. Working days exclude
Sundays and the official Central Government closed holidays (data/india_holidays.csv).
The patterns (e.g. festival leave clustering near festival dates) are assumptions
written into this file so that the demo has something to show; they are not findings
about real employees.

Run:  python -m src.synthetic_data
"""
import numpy as np
import pandas as pd

from src.calendar_india import FESTIVAL_WINDOW, festival_dates, load_holidays, working_days
from src.config import ATTENDANCE_COLUMNS, SYNTHETIC_CSV, SYNTHETIC_LABEL

SEED = 42
N_EMPLOYEES = 120
START_DATE, END_DATE = "2025-01-01", "2026-12-14"
DEPARTMENTS = ["Assembly", "Body Shop", "Paint Shop", "Quality",
               "Maintenance", "Logistics", "Engineering", "Human Resources"]
DEPARTMENT_WEIGHTS = [0.24, 0.16, 0.12, 0.12, 0.11, 0.11, 0.09, 0.05]
LEAVE_YEAR_START_MONTH = 4                                   # leave year runs April to March
ANNUAL_LIMITS = {"Casual Leave": 7, "Earned Leave": 25}   # CL 7; PL 15 + 10 additional PL
FESTIVAL_BOOST_DAYS = 3     # festival leave is assumed to cluster this close to a festival holiday

# category: (daily chance of starting, possible durations in working days, recorded reasons)
PROFILES = {
    "Pooja / Festival Vacation": (0.0007, [1, 2, 2, 3, 4], ["Festival vacation request", "Pooja leave request"]),
    "Sick Leave":      (0.0065, [1, 1, 2, 2, 3, 5], ["Reported unwell", "Medical certificate submitted"]),
    "Casual Leave":    (0.0080, [1, 1, 1, 2], ["Casual leave application"]),
    "Earned Leave":    (0.0025, [3, 4, 5, 6, 8, 10], ["Planned annual leave"]),
    "Emergency Leave": (0.0015, [1, 1, 2, 3], ["Urgent matter reported"]),
    "Personal Leave":  (0.0028, [1, 1, 2], ["Personal work"]),
    "Unpaid Leave":    (0.0007, [2, 3, 5, 8], ["Leave without pay request"]),
    "Other Leave":     (0.0009, [1, 2, 5, 10], ["Official or special leave"]),
    "Unapproved Absence":  (0.0016, [1, 1, 2], ["No approved leave application"]),
    "Reason Not Recorded": (0.0014, [1, 1, 2], [""]),
}


def _start_probabilities(date: pd.Timestamp, festivals: np.ndarray) -> np.ndarray:
    """Base chances, adjusted by the generator's assumed patterns (all are assumptions)."""
    p = {name: profile[0] for name, profile in PROFILES.items()}
    near = (int(np.abs((festivals - np.datetime64(date.date())).astype(int)).min())
            if len(festivals) else FESTIVAL_WINDOW)
    if near <= FESTIVAL_BOOST_DAYS:
        p["Pooja / Festival Vacation"] = 0.010
    if date.month in (6, 7, 8, 9):
        p["Sick Leave"] *= 1.7
    if date.month in (5, 12):
        p["Earned Leave"] *= 2.2
    if date.dayofweek in (0, 5):          # Monday, Saturday
        p["Casual Leave"] *= 1.6
    return np.array(list(p.values()))


def generate(seed: int = SEED, n_employees: int = N_EMPLOYEES) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    holidays = load_holidays()
    festivals = festival_dates(holidays)
    days = working_days(START_DATE, END_DATE, holidays)
    # Extra future days so leave that runs past END_DATE still has a real end date.
    calendar = working_days(START_DATE, "2027-02-15", holidays)
    names = list(PROFILES)
    rows = []

    for number in range(1, n_employees + 1):
        used = {}                                   # (category, year) -> days taken
        emp_id = f"DEMO{number:04d}"
        emp_name = f"Demo Employee {number:03d}"
        department = rng.choice(DEPARTMENTS, p=DEPARTMENT_WEIGHTS)
        i = 0
        while i < len(days):
            probabilities = _start_probabilities(days[i], festivals)
            draw = rng.random()
            cumulative = np.cumsum(probabilities)
            if draw >= cumulative[-1]:
                rows.append((days[i], emp_id, emp_name, department, "Present",
                             "", pd.NaT, pd.NaT, np.nan, "", "", SYNTHETIC_LABEL))
                i += 1
                continue
            category = names[int(np.searchsorted(cumulative, draw, side="right"))]
            _, durations, reasons = PROFILES[category]
            duration = int(rng.choice(durations))
            reason = str(rng.choice(reasons))
            span = days[i:i + duration]
            if category in ANNUAL_LIMITS:
                leave_years = np.where(span.month >= LEAVE_YEAR_START_MONTH, span.year, span.year - 1)
                per_year = pd.Series(leave_years).value_counts()
                if any(used.get((category, y), 0) + n > ANNUAL_LIMITS[category] for y, n in per_year.items()):
                    # Quota exhausted: no leave of this type is booked, the employee works.
                    rows.append((days[i], emp_id, emp_name, department, "Present",
                                 "", pd.NaT, pd.NaT, np.nan, "", "", SYNTHETIC_LABEL))
                    i += 1
                    continue
                for y, n in per_year.items():
                    used[(category, y)] = used.get((category, y), 0) + n
            approval = {"Unapproved Absence": "Not Approved",
                        "Reason Not Recorded": "Pending Review"}.get(category, "Approved")
            start, end = calendar[i], calendar[i + duration - 1]
            for day in span:
                rows.append((day, emp_id, emp_name, department, "Absent", category,
                             start, end, duration, reason, approval, SYNTHETIC_LABEL))
            i += duration

    frame = pd.DataFrame(rows, columns=ATTENDANCE_COLUMNS)
    return frame.sort_values(["date", "employee_id"]).reset_index(drop=True)


def main() -> None:
    frame = generate()
    SYNTHETIC_CSV.parent.mkdir(exist_ok=True)
    frame.to_csv(SYNTHETIC_CSV, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {len(frame):,} synthetic rows to {SYNTHETIC_CSV}")


if __name__ == "__main__":
    main()
