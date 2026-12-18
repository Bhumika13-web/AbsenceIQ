"""Turn an HR export with unknown headers into the standard attendance register.

Nothing here makes network calls and nothing is written to disk. Two layouts are understood:
  daily   - one row per employee per date, with an attendance status (Present / Absent / codes)
  records - one row per leave application (employee, leave type, from date, to date)
Column names and raw codes (CL, SL, PL, LWP ...) are guessed, and every guess can be
corrected by the user before the data is used.
"""
import csv
import re
from dataclasses import dataclass, field
from io import BytesIO, StringIO

import numpy as np
import pandas as pd

from src.calendar_india import load_holidays, working_days
from src.config import ATTENDANCE_COLUMNS, LEAVE_CATEGORIES, UPLOAD_LABEL
from src.data_preprocessing import validate_attendance

FIELDS = ["employee_id", "employee_name", "department", "date", "attendance_status",
          "leave_category", "recorded_reason", "leave_start_date", "leave_end_date",
          "leave_duration_days", "approval_status"]
REQUIRED = {"daily": ["employee_id", "date", "attendance_status"],
            "records": ["employee_id", "leave_start_date"]}
FIELD_LABELS = {
    "employee_id": "Employee ID", "employee_name": "Employee name", "department": "Department",
    "date": "Attendance date", "attendance_status": "Attendance status / code",
    "leave_category": "Leave type", "recorded_reason": "Recorded reason / remarks",
    "leave_start_date": "Leave start date", "leave_end_date": "Leave end date",
    "leave_duration_days": "Leave days", "approval_status": "Approval status"}

SYNONYMS = {
    "employee_id": ["employee id", "emp id", "empid", "emp no", "emp code", "employee code", "employee number",
                    "employee no", "personnel number", "personnel no", "pers no", "staff id", "staff no",
                    "ticket no", "token no", "pno", "p no", "sap id", "badge no", "worker id", "id"],
    "employee_name": ["employee name", "emp name", "name", "full name", "staff name", "worker name"],
    "department": ["department", "dept", "dept name", "department name", "division", "section", "shop",
                   "cost center", "cost centre", "org unit", "organizational unit", "function"],
    "date": ["date", "attendance date", "work date", "punch date", "log date", "txn date", "transaction date"],
    "attendance_status": ["attendance status", "status", "attendance", "present absent", "att status",
                          "day status", "attendance code", "attendance type", "shift status"],
    "leave_category": ["leave type", "leave category", "leave code", "type of leave", "absence type",
                       "absence category", "leave name", "leave kind", "absence code"],
    "recorded_reason": ["reason", "leave reason", "remarks", "remark", "reason for leave",
                        "reason for absence", "comments", "narration"],
    "leave_start_date": ["leave start date", "start date", "from date", "leave from", "from", "begin date",
                         "leave begin date", "date from", "start", "leave start"],
    "leave_end_date": ["leave end date", "end date", "to date", "leave to", "to", "till date", "date to",
                       "end", "leave end"],
    "leave_duration_days": ["leave duration", "duration", "no of days", "number of days", "days",
                            "leave days", "total days", "leave count", "days taken"],
    "approval_status": ["approval status", "approval", "approved", "status of approval", "leave status",
                        "request status", "workflow status", "sanction status", "approved status"],
}

PRESENT_WORDS = r"^(p|pr|present|wfh|work from home|od|on duty|tour|training|deputation|half day present|1)$"
OFF_WORDS = (r"^(wo|w off|weekly off|week off|off|h|ph|fh|nh|holiday|public holiday|festival holiday|"
             r"rest day|ro|na|n a|nan|none|-|)$")
CATEGORY_RULES = [
    ("Unpaid Leave", r"\b(lwp|lop|loss of pay|leave without pay|without pay|unpaid)\b"),
    ("Unapproved Absence", r"\b(unauthori[sz]ed|unapproved|not approved|awol|uninformed|unintimated|"
                           r"no intimation|absconding|absent without|ua)\b"),
    ("Pooja / Festival Vacation", r"\b(pooja|puja|festival|diwali|deepavali|dussehra|dasara|ganesh|navratri|"
                                  r"durga|holi|eid|onam|pongal|christmas|vacation pooja)\b"),
    ("Sick Leave", r"\b(sick|sl|medical|illness|esi|hospital|health|fever|injury|ill)\b"),
    ("Casual Leave", r"\b(casual|cl)\b"),
    ("Earned Leave", r"\b(earned|el|privilege|provisional|pl|apl|annual|vacation|paid leave)\b"),
    ("Emergency Leave", r"\b(emergency|urgent|bereavement|death|funeral)\b"),
    ("Personal Leave", r"\b(personal|pvt)\b"),
    ("Other Leave", r"\b(comp off|compensatory|maternity|paternity|marriage|special|optional|official|"
                    r"study|sabbatical|ml)\b"),
    ("Reason Not Recorded", r"^(|na|n a|nan|none|null|unknown|not recorded|not available|-)$"),
]
FESTIVAL_REMARK_RE = (r"\b(?:pooja|puja|festival|diwali|deepavali|dussehra|dasara|dasera|ganesh|ganpati|navratri|"
                      r"durga|holi|eid|onam|pongal|christmas|rakhi|raksha bandhan|chhath|vishu|ugadi|"
                      r"gudi padwa|baisakhi|janmashtami|ram navami|guru nanak|muharram|bakrid)\b")
FESTIVAL_RECLASSIFY_FROM = ["Casual Leave", "Earned Leave", "Personal Leave", "Other Leave"]
APPROVED_RE = r"\b(approved|sanctioned|granted|accepted|auto approved)\b"
REJECTED_RE = r"\b(not approved|unapproved|rejected|declined|denied|disapproved|cancelled|canceled)\b"
PENDING_RE = r"\b(pending|awaiting|submitted|applied|draft|open|in process|under process)\b"


@dataclass
class ImportReport:
    layout: str = ""
    rows_in: int = 0
    rows_out: int = 0
    employees: int = 0
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def norm(text) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(text).lower())).strip()


def read_table(content: bytes, filename: str = "upload.csv") -> pd.DataFrame:
    """Read CSV / Excel as plain text so IDs like 00123 keep their zeros."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        frame = pd.read_excel(BytesIO(content), dtype=str)
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        try:
            dialect = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|")
            sep = dialect.delimiter
        except csv.Error:
            sep = ","
        frame = pd.read_csv(StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.dropna(how="all")
    return frame.loc[:, [c for c in frame.columns if not c.startswith("Unnamed")]]


def guess_mapping(columns) -> dict:
    """field -> column, using exact then word-subset matches on the header text."""
    cleaned = {c: norm(c) for c in columns}
    scores = []
    for field_name, names in SYNONYMS.items():
        for column, text in cleaned.items():
            for synonym in names:
                if text == synonym:
                    scores.append((3 + len(synonym) / 100, field_name, column))
                elif synonym != "id" and len(synonym.split()) > 1 and set(synonym.split()) <= set(text.split()):
                    scores.append((1 + len(synonym) / 100, field_name, column))
    mapping, used = {}, set()
    for _, field_name, column in sorted(scores, reverse=True):
        if field_name not in mapping and column not in used:
            mapping[field_name] = column
            used.add(column)
    return mapping


def guess_layout(mapping: dict) -> str:
    if "date" in mapping and "attendance_status" in mapping:
        return "daily"
    if "leave_start_date" in mapping:
        return "records"
    return "unknown"


def suggest_category(raw) -> str:
    text = norm(raw)
    for category, pattern in CATEGORY_RULES:
        if re.search(pattern, text):
            return category
    return "Other Leave"


def suggest_status(raw) -> str:
    text = norm(raw)
    if re.match(PRESENT_WORDS, text):
        return "Present"
    if re.match(OFF_WORDS, text):
        return "Ignore"
    if re.search(r"\b(absent|abs|ab|a|leave|l|cl|sl|el|pl|lwp|lop|ml|co|comp off)\b", text):
        return "Absent"
    return "Ignore"


def normalise_approval(raw) -> str:
    text = norm(raw)
    if not text:
        return ""
    if re.search(REJECTED_RE, text):
        return "Not Approved"
    if re.search(APPROVED_RE, text):
        return "Approved"
    if re.search(PENDING_RE, text):
        return "Pending Review"
    return "Pending Review"


def value_table(series: pd.Series, suggester) -> pd.DataFrame:
    """Distinct raw values with counts and a suggested target, for the user to review."""
    counts = series.fillna("").astype(str).str.strip().value_counts()
    return pd.DataFrame({"raw_value": counts.index, "rows": counts.values,
                         "mapped_to": [suggester(v) for v in counts.index]})


def to_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype(str).str.strip().mask(lambda s: s == ""), errors="coerce",
                          dayfirst=True, format="mixed").dt.normalize()


def clean_ids(series: pd.Series) -> pd.Series:
    ids = series.fillna("").astype(str).str.strip()
    return ids.str.replace(r"\.0+$", "", regex=True)


def _pick(frame, mapping, name, default=""):
    column = mapping.get(name)
    return frame[column].fillna("").astype(str).str.strip() if column in frame else pd.Series(default, index=frame.index)


def build_register(frame: pd.DataFrame, mapping: dict, layout: str, category_map: dict | None = None,
                   status_map: dict | None = None, holidays: pd.DataFrame | None = None,
                   weekly_off=(6,), closed_scope: str = "national", roster: pd.DataFrame | None = None,
                   assume_approved_if_missing: bool = True, max_rows: int = 2_500_000,
                   festival_from_remarks: bool = False):
    """Return (register, ImportReport). Raises ValueError with a plain message on bad input."""
    report = ImportReport(layout=layout, rows_in=len(frame))
    missing = [FIELD_LABELS[f] for f in REQUIRED.get(layout, []) if f not in mapping]
    if layout not in REQUIRED or missing:
        raise ValueError("Please map these columns first: " + (", ".join(missing) or "layout unknown"))
    category_map = category_map or {}
    holidays = holidays if holidays is not None else load_holidays()
    df = pd.DataFrame(index=frame.index)
    df["employee_id"] = clean_ids(_pick(frame, mapping, "employee_id"))
    df["employee_name"] = _pick(frame, mapping, "employee_name")
    df["department"] = _pick(frame, mapping, "department").replace("", "Not provided")
    df["recorded_reason"] = _pick(frame, mapping, "recorded_reason")
    raw_category = _pick(frame, mapping, "leave_category")
    df["leave_category"] = raw_category.map(lambda v: category_map.get(v, suggest_category(v)))
    if "leave_category" not in mapping:
        report.notes.append("No leave-type column: every absence is shown as 'Reason Not Recorded'.")
        df["leave_category"] = "Reason Not Recorded"
    if festival_from_remarks and "recorded_reason" in mapping:
        # Uses only what HR recorded in the remarks; leave types such as Sick or Emergency are never changed.
        hit = (df["leave_category"].isin(FESTIVAL_RECLASSIFY_FROM)
               & df["recorded_reason"].str.lower().str.contains(FESTIVAL_REMARK_RE, regex=True, na=False))
        df.loc[hit, "leave_category"] = "Pooja / Festival Vacation"
        report.notes.append(f"{int(hit.sum())} rows booked as casual/earned/personal/other leave were classified as "
                            "'Pooja / Festival Vacation' because the recorded remarks mention a festival or pooja.")
    if "approval_status" in mapping:
        df["approval_status"] = _pick(frame, mapping, "approval_status").map(normalise_approval)
    else:
        df["approval_status"] = ""
        if assume_approved_if_missing:
            report.notes.append("No approval column: recorded leave types are shown as 'Approved'. "
                                "This is an assumption; unapproved/not-recorded categories are unaffected.")
    if (df["employee_id"] == "").any():
        n = int((df["employee_id"] == "").sum())
        report.warnings.append(f"{n} rows without an employee ID were dropped.")
        keep = df["employee_id"] != ""
        df, frame = df[keep], frame[keep]

    if layout == "daily":
        df["date"] = to_dates(_pick(frame, mapping, "date"))
        bad = int(df["date"].isna().sum())
        if bad > 0.05 * max(len(df), 1):
            raise ValueError(f"{bad} of {len(df)} dates could not be read. Use YYYY-MM-DD or DD/MM/YYYY.")
        if bad:
            report.warnings.append(f"{bad} rows with unreadable dates were dropped.")
        raw_status = _pick(frame, mapping, "attendance_status")
        status_map = status_map or {}
        df["attendance_status"] = raw_status.map(lambda v: status_map.get(v, suggest_status(v)))
        ignored = int((df["attendance_status"] == "Ignore").sum())
        if ignored:
            report.notes.append(f"{ignored} rows (weekly off, holidays or unmapped codes) were left out.")
        df = df[(df["attendance_status"] != "Ignore") & df["date"].notna()].copy()
        # A leave type on a 'Present' row is meaningless; an absence needs approval wording.
        absent = df["attendance_status"] == "Absent"
        if "leave_category" not in mapping:
            df.loc[absent, "leave_category"] = "Reason Not Recorded"
        df.loc[~absent, ["leave_category", "recorded_reason", "approval_status"]] = ""
        if assume_approved_if_missing and "approval_status" not in mapping:
            counted = absent & ~df["leave_category"].isin(["Unapproved Absence", "Reason Not Recorded"])
            df.loc[counted, "approval_status"] = "Approved"
        df.loc[absent & (df["leave_category"] == "Unapproved Absence") & (df["approval_status"] == ""),
               "approval_status"] = "Not Approved"
        df.loc[absent & (df["leave_category"] == "Reason Not Recorded") & (df["approval_status"] == ""),
               "approval_status"] = "Pending Review"
        for column in ["leave_start_date", "leave_end_date", "leave_duration_days"]:
            df[column] = to_dates(_pick(frame.loc[df.index], mapping, column)) if "date" in column else \
                pd.to_numeric(_pick(frame.loc[df.index], mapping, column), errors="coerce")
        df["data_source"] = UPLOAD_LABEL
        register = validate_attendance(df.drop_duplicates(["date", "employee_id"], keep="first"))
    else:
        register = _expand_records(df, frame, mapping, holidays, weekly_off, closed_scope,
                                   roster, report, max_rows,
                                   assume_approved_if_missing)
    register["data_source"] = UPLOAD_LABEL
    report.rows_out = len(register)
    report.employees = register["employee_id"].nunique()
    return register, report


def _expand_records(df, frame, mapping, holidays, weekly_off, closed_scope, roster, report, max_rows,
                    assume_approved=True):
    start = to_dates(_pick(frame, mapping, "leave_start_date"))
    end = to_dates(_pick(frame, mapping, "leave_end_date")) if "leave_end_date" in mapping else start
    days_given = pd.to_numeric(_pick(frame, mapping, "leave_duration_days"), errors="coerce")
    end = end.fillna(start)
    bad = int(start.isna().sum())
    if bad > 0.05 * max(len(df), 1):
        raise ValueError(f"{bad} of {len(df)} leave start dates could not be read.")
    if bad:
        report.warnings.append(f"{bad} leave records with unreadable start dates were dropped.")
    ok = start.notna()
    df, start, end, days_given = df[ok], start[ok], end[ok], days_given[ok]
    if (end < start).any():
        report.warnings.append(f"{int((end < start).sum())} records end before they start; end set to start.")
        end = end.where(end >= start, start)
    if df.empty:
        raise ValueError("No usable leave records were found.")

    first, last = start.min(), end.max()
    calendar = working_days(first, last + pd.Timedelta(days=45), holidays, weekly_off, closed_scope)
    if "leave_end_date" not in mapping and days_given.notna().any():
        # Only a start date and a day count: end = start + (days - 1) working days.
        i0 = calendar.searchsorted(start.to_numpy(), side="left")
        n = days_given.fillna(1).clip(lower=1).astype(int).to_numpy()
        index = np.minimum(i0 + n - 1, len(calendar) - 1)
        end = pd.Series(calendar[index], index=df.index)
        report.notes.append("End date computed from start date + number of days (working days).")
    last = min(end.max(), last)
    calendar = calendar[calendar <= last]

    employees = (df.groupby("employee_id").agg(employee_name=("employee_name", "first"),
                                               department=("department", "first")).reset_index())
    if roster is not None:
        master = roster.copy()
        master = master.drop_duplicates("employee_id")
        employees = pd.concat([master, employees[~employees["employee_id"].isin(master["employee_id"])]])
        report.notes.append(f"Employee list: {len(master)} employees from the roster file.")
    else:
        report.warnings.append("No employee list was supplied, so only employees who appear in the file are "
                               "counted. Employees with no leave records are missing, which overstates "
                               "absenteeism rates. Add a roster (employee_id, name, department) for true rates.")
    employees["employee_name"] = employees["employee_name"].mask(employees["employee_name"] == "").fillna(employees["employee_id"])

    if len(employees) * len(calendar) > max_rows:
        keep_days = max(int(max_rows // max(len(employees), 1)), 30)
        calendar = calendar[-keep_days:]
        report.warnings.append(f"The file is very large, so only the most recent {len(calendar)} working days "
                               f"({calendar[0]:%d %b %Y} to {calendar[-1]:%d %b %Y}) are analysed.")

    # Expand each leave record into its working days.
    i0 = calendar.searchsorted(start.to_numpy(), side="left")
    i1 = calendar.searchsorted(end.to_numpy(), side="right")
    lengths = np.maximum(i1 - i0, 0)
    record_row = np.repeat(np.arange(len(df)), lengths)
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    day_index = np.repeat(i0, lengths) + offsets
    spans = pd.DataFrame({
        "date": calendar[day_index], "employee_id": df["employee_id"].to_numpy()[record_row],
        "leave_category": df["leave_category"].to_numpy()[record_row],
        "recorded_reason": df["recorded_reason"].to_numpy()[record_row],
        "approval_status": df["approval_status"].to_numpy()[record_row],
        "leave_start_date": start.to_numpy()[record_row], "leave_end_date": end.to_numpy()[record_row],
        "leave_duration_days": np.repeat(np.maximum(i1 - i0, 1), lengths)})
    none = spans["approval_status"] == ""
    counted = ~spans["leave_category"].isin(["Unapproved Absence", "Reason Not Recorded"])
    if "approval_status" not in mapping and assume_approved:
        spans.loc[none & counted, "approval_status"] = "Approved"
    spans.loc[none & (spans["leave_category"] == "Unapproved Absence"), "approval_status"] = "Not Approved"
    spans.loc[none & (spans["leave_category"] == "Reason Not Recorded"), "approval_status"] = "Pending Review"
    # Approved records win if two records cover the same employee-day.
    spans["_rank"] = spans["approval_status"].map({"Approved": 0, "Pending Review": 1, "Not Approved": 2}).fillna(1)
    overlaps = int(spans.duplicated(["date", "employee_id"]).sum())
    if overlaps:
        report.warnings.append(f"{overlaps} employee-days were covered by overlapping leave records; "
                               "the approved one was kept.")
    spans = spans.sort_values("_rank").drop_duplicates(["date", "employee_id"]).drop(columns="_rank")

    grid = pd.MultiIndex.from_product([calendar, employees["employee_id"]], names=["date", "employee_id"]).to_frame(index=False)
    grid = grid.merge(employees, on="employee_id", how="left").merge(spans, on=["date", "employee_id"], how="left")
    absent = grid["leave_category"].notna()
    grid["attendance_status"] = np.where(absent, "Absent", "Present")
    for column in ["leave_category", "recorded_reason", "approval_status"]:
        grid[column] = grid[column].fillna("")
    grid["data_source"] = UPLOAD_LABEL
    report.notes.append(f"Leave records expanded to a daily register over {len(calendar)} working days "
                        f"(weekly off: {', '.join(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][d] for d in weekly_off)}).")
    return grid[ATTENDANCE_COLUMNS].sort_values(["date", "employee_id"]).reset_index(drop=True)


def read_roster(content: bytes, filename: str) -> pd.DataFrame:
    """Optional employee master list: employee_id, employee_name, department."""
    frame = read_table(content, filename)
    mapping = guess_mapping(frame.columns)
    if "employee_id" not in mapping:
        raise ValueError("The employee list needs an Employee ID column.")
    out = pd.DataFrame({"employee_id": clean_ids(frame[mapping["employee_id"]]),
                        "employee_name": frame[mapping["employee_name"]].fillna("") if "employee_name" in mapping else "",
                        "department": frame[mapping["department"]].fillna("Not provided") if "department" in mapping else "Not provided"})
    return out[out["employee_id"] != ""]
