"""Absence detection, filtering, leave-reason summaries and report export.

Everything here reports what HR has RECORDED. Nothing is inferred or predicted.
"""
from io import BytesIO

import pandas as pd

from src.config import LEAVE_CATEGORIES

BUCKETS = ["Approved Leave", "Unapproved Absence", "Reason Not Recorded", "Approval Pending"]


def absence_bucket(register: pd.DataFrame) -> pd.Series:
    """Put every absent row in exactly one bucket (blank for present rows)."""
    absent = register["attendance_status"] == "Absent"
    category, approval = register["leave_category"], register["approval_status"].str.lower()
    bucket = pd.Series("", index=register.index, dtype=object)
    bucket[absent] = "Approval Pending"
    bucket[absent & (approval == "approved")] = "Approved Leave"
    bucket[absent & ((category == "Unapproved Absence") | (approval == "not approved"))] = "Unapproved Absence"
    bucket[absent & (category == "Reason Not Recorded")] = "Reason Not Recorded"
    return bucket


# One simple grouping of every employee-day: here, or away with / without approval.
CLUSTERS = ["Present", "Absent: approved", "Absent: not approved", "Absent: approval pending"]
_CLUSTER_OF_BUCKET = {"Approved Leave": "Absent: approved", "Unapproved Absence": "Absent: not approved",
                      "Reason Not Recorded": "Absent: not approved", "Approval Pending": "Absent: approval pending"}


def attendance_cluster(register: pd.DataFrame) -> pd.Series:
    """Present / approved absence / not-approved absence / approval pending, for every row.

    "Not approved" covers refused approval, Unapproved Absence and Reason Not Recorded: in all three HR holds no
    approved leave for the day. "Approval pending" is kept apart because the decision has not been made yet.
    """
    cluster = absence_bucket(register).map(_CLUSTER_OF_BUCKET)
    return cluster.fillna("Present").astype(pd.CategoricalDtype(CLUSTERS))


def with_cluster(register: pd.DataFrame) -> pd.DataFrame:
    """The register with an attendance_cluster column (returned unchanged if it already has one)."""
    if "attendance_cluster" in register.columns:
        return register
    frame = register.copy()
    frame["attendance_cluster"] = attendance_cluster(frame)
    return frame


def cluster_table(register: pd.DataFrame, by: str = "department") -> pd.DataFrame:
    """Rows per `by` (department by default), one column per cluster. For one date the counts are employees."""
    cluster = register["attendance_cluster"] if "attendance_cluster" in register.columns \
        else attendance_cluster(register)
    table = pd.crosstab(register[by], cluster).reindex(columns=CLUSTERS, fill_value=0)
    return table.rename_axis(by)


def summary(register: pd.DataFrame) -> dict:
    """Headline counts. For one date these are employees; for a range, employee-days."""
    bucket = absence_bucket(register)
    total = len(register)
    absent = int((register["attendance_status"] == "Absent").sum())
    result = {"total": total, "present": total - absent, "absent": absent,
              "rate": 100 * absent / total if total else 0.0}
    result.update({name: int((bucket == name).sum()) for name in BUCKETS})
    return result


def filter_register(register, start=None, end=None, employee_id="", departments=None,
                    categories=None, statuses=None, clusters=None) -> pd.DataFrame:
    mask = pd.Series(True, index=register.index)
    if start is not None:
        mask &= register["date"] >= pd.Timestamp(start)
    if end is not None:
        mask &= register["date"] <= pd.Timestamp(end)
    if employee_id.strip():
        mask &= register["employee_id"].str.contains(employee_id.strip(), case=False, regex=False)
    if departments:
        mask &= register["department"].isin(departments)
    if categories:
        mask &= register["leave_category"].isin(categories)
    if statuses:
        mask &= register["attendance_status"].isin(statuses)
    if clusters:
        mask &= (register["attendance_cluster"] if "attendance_cluster" in register.columns
                 else attendance_cluster(register)).isin(clusters)
    return register[mask]


def absences(register: pd.DataFrame) -> pd.DataFrame:
    return register[register["attendance_status"] == "Absent"]


def category_summary(register: pd.DataFrame) -> pd.DataFrame:
    """Employees, absence days and share of all absence days for every category."""
    absent = absences(register)
    grouped = absent.groupby("leave_category")
    table = pd.DataFrame({"employees": grouped["employee_id"].nunique(), "absence_days": grouped.size()})
    table = table.reindex(LEAVE_CATEGORIES, fill_value=0).fillna(0).astype(int)
    table["percent_of_absences"] = (100 * table["absence_days"] / max(len(absent), 1)).round(1)
    return table.rename_axis("leave_category").reset_index()


def department_distribution(register: pd.DataFrame) -> pd.DataFrame:
    """Absence days per department and category."""
    absent = absences(register)
    table = pd.crosstab(absent["department"], absent["leave_category"])
    return table.reindex(columns=[c for c in LEAVE_CATEGORIES if c in table.columns])


def department_availability(register: pd.DataFrame) -> pd.DataFrame:
    grouped = register.assign(absent=register["attendance_status"].eq("Absent")).groupby("department")
    table = pd.DataFrame({"scheduled_days": grouped.size(), "absent_days": grouped["absent"].sum()})
    table["absence_rate_pct"] = (100 * table["absent_days"] / table["scheduled_days"]).round(2)
    table["availability_pct"] = (100 - table["absence_rate_pct"]).round(2)
    return table.reset_index().sort_values("absence_rate_pct", ascending=False)


def monthly_trend(register: pd.DataFrame) -> pd.DataFrame:
    frame = register.assign(month=register["date"].dt.to_period("M").dt.to_timestamp(),
                            absent=register["attendance_status"].eq("Absent"))
    table = frame.groupby("month").agg(scheduled_days=("absent", "size"), absent_days=("absent", "sum"))
    table["absence_rate_pct"] = (100 * table["absent_days"] / table["scheduled_days"]).round(2)
    return table.reset_index()


def monthly_by_category(register: pd.DataFrame) -> pd.DataFrame:
    absent = absences(register)
    month = absent["date"].dt.strftime("%Y-%m").rename("month")
    table = pd.crosstab(month, absent["leave_category"])
    return table.reindex(columns=[c for c in LEAVE_CATEGORIES if c in table.columns])


def weekday_pattern(register: pd.DataFrame) -> pd.DataFrame:
    """Absence RATE by department and weekday, so busier weekdays compare fairly."""
    frame = register.assign(weekday=register["date"].dt.day_name(),
                            absent=register["attendance_status"].eq("Absent"))
    table = frame.pivot_table(index="department", columns="weekday", values="absent", aggfunc="mean")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    return (100 * table.reindex(columns=[d for d in order if d in table.columns])).round(2)


def leave_year(dates: pd.Series, start_month: int = 4) -> pd.Series:
    """Leave year as the calendar year it starts in (April 2026 to March 2027 is 2026)."""
    return dates.dt.year.where(dates.dt.month >= start_month, dates.dt.year - 1)


def leave_balance(register: pd.DataFrame, year: int, entitlements: dict, start_month: int = 4) -> pd.DataFrame:
    """Days taken per employee in one leave year, against yearly limits where a limit is known.

    entitlements maps a leave category to its yearly limit, or to None when no limit is known
    (days are then only counted). Counts approved and pending days; rejected leave is not counted.
    Carry-forward, encashment and opening balances are unknown, so this compares the year's
    usage with the yearly limit only.
    """
    frame = register[leave_year(register["date"], start_month) == year]
    people = (frame.groupby("employee_id").agg(employee_name=("employee_name", "first"),
                                                department=("department", "first")).reset_index())
    taken = frame[(frame["attendance_status"] == "Absent")
                  & (frame["approval_status"].str.lower() != "not approved")]
    used = pd.crosstab(taken["employee_id"], taken["leave_category"]).reindex(
        columns=list(entitlements), fill_value=0)
    table = people.merge(used, left_on="employee_id", right_index=True, how="left")
    for category, limit in entitlements.items():
        days = table[category].fillna(0).astype(int)
        table[f"{category} used"] = days
        if limit is not None:
            table[f"{category} balance"] = limit - days
            table[f"{category} status"] = pd.Series(
                ["Exceeded limit" if d > limit else "Limit reached" if d == limit else "Within limit" for d in days],
                index=table.index)
        table = table.drop(columns=category)
    return table.sort_values(f"{list(entitlements)[0]} used", ascending=False).reset_index(drop=True)


def employee_record(register: pd.DataFrame, employee_id: str, date) -> pd.Series | None:
    rows = register[(register["employee_id"].str.upper() == employee_id.strip().upper())
                    & (register["date"] == pd.Timestamp(date))]
    return rows.iloc[0] if len(rows) else None


def leave_history(register: pd.DataFrame, employee_id: str) -> pd.DataFrame:
    rows = absences(register)
    rows = rows[rows["employee_id"].str.upper() == employee_id.strip().upper()]
    columns = ["leave_category", "leave_start_date", "leave_end_date",
               "leave_duration_days", "recorded_reason", "approval_status"]
    # Rows without a start date are kept as individual days.
    keyed = rows.assign(_key=rows["leave_start_date"].fillna(rows["date"]))
    return (keyed.drop_duplicates(["_key", "leave_category"])
            .sort_values("_key", ascending=False)[columns].reset_index(drop=True))


def _safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Stop text such as '=HYPERLINK(...)' being run as a formula by Excel."""
    frame = frame.copy()
    for column in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            frame[column] = frame[column].dt.strftime("%Y-%m-%d")
        elif not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].map(
                lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
    return frame


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return _safe(frame).to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(sheets: dict) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            _safe(frame).to_excel(writer, sheet_name=name[:31], index=False)
            worksheet = writer.sheets[name[:31]]
            worksheet.freeze_panes = "A2"
            for cell in worksheet[1]:
                worksheet.column_dimensions[cell.column_letter].width = max(16, len(str(cell.value)) + 3)
    return buffer.getvalue()
