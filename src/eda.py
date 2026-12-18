"""Exploratory data analysis: writes reports/eda_summary.txt and static figures.

Run:  python -m src.eda
"""
import calendar

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR, REPORTS_DIR
from src.data_preprocessing import clean_kaggle, load_attendance, load_kaggle

BLUE = "#1f4e8c"
WEEKDAYS = {2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri"}


def _bar(series, title, xlabel, filename, horizontal=False):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series.plot(kind="barh" if horizontal else "bar", ax=ax, color=BLUE)
    ax.set_title(title)
    ax.set_xlabel("Records" if horizontal else xlabel)
    ax.set_ylabel(xlabel if horizontal else "Records")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=130)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_kaggle()
    data, log = clean_kaggle(raw)
    hours = data["Absenteeism time in hours"]

    top = data["reason_description"].value_counts().head(12).iloc[::-1]
    _bar(top, "Real data: most frequent reason codes", "Reason", "kaggle_reasons.png", horizontal=True)
    months = data["Month of absence"].value_counts().sort_index()
    months.index = [calendar.month_abbr[m] for m in months.index]
    _bar(months, "Real data: records by month (3 years combined)", "Month", "kaggle_months.png")
    days = data["Day of the week"].value_counts().sort_index().rename(index=WEEKDAYS)
    _bar(days, "Real data: records by weekday", "Weekday", "kaggle_weekdays.png")
    _bar(hours.value_counts().sort_index(), "Real data: hours lost per record", "Hours", "kaggle_hours.png")

    table = data.pivot_table(index="Day of the week", columns="Month of absence",
                             values="ID", aggfunc="count", fill_value=0).rename(index=WEEKDAYS)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Real data: absence records by weekday and month")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "kaggle_weekday_month_heatmap.png", dpi=130)
    plt.close(fig)

    register = load_attendance()
    absent = register[register["attendance_status"] == "Absent"]
    lines = [
        "EXPLORATORY DATA ANALYSIS",
        "=" * 60,
        "",
        "A. REAL PUBLIC DATA (Absenteeism at work, courier company, Brazil, 2007-2010)",
        f"Raw shape: {raw.shape[0]} rows x {raw.shape[1]} columns",
        f"Cleaning log: {log}",
        "Note: the 34 exact duplicates were removed as requested. The file has no record ID",
        "or full date, so some of them could be genuine repeat absences.",
        f"Employees: {data['ID'].nunique()}",
        f"Hours per record: median {hours.median():.0f}, mean {hours.mean():.1f}, max {hours.max()}",
        "",
        "Mapped HR categories:", data["leave_category"].value_counts().to_string(),
        "",
        "Model experiment groups:", data["reason_group"].value_counts().to_string(),
        "",
        "Records by weekday:", days.to_string(),
        "",
        "B. SYNTHETIC DEMO DATA (invented; patterns are generator assumptions)",
        f"Rows: {len(register):,}  Employees: {register['employee_id'].nunique()}  "
        f"Dates: {register['date'].min():%Y-%m-%d} to {register['date'].max():%Y-%m-%d}",
        f"Absent employee-days: {len(absent):,} ({len(absent) / len(register):.2%})",
        "",
        "Absent days by category:", absent["leave_category"].value_counts().to_string(),
    ]
    (REPORTS_DIR / "eda_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("EDA written to", REPORTS_DIR)


if __name__ == "__main__":
    main()
