"""Indian holiday calendar and working-day helpers.

data/india_holidays.csv holds the Central Government closed holidays for 2025 and 2026
(DoPT orders). Plants follow their own state and company calendars, so HR can supply a
replacement file with the same columns: date, name, scope, is_festival.
scope = "All offices" (compulsory everywhere) or "Delhi list only" (optional elsewhere).
is_national = 1 for the company's national days (Republic Day, May Day, Independence Day, Gandhi Jayanti).

Company policy used by default: ONLY the national holidays are closed days. Festivals are
working days, and employees who want them off take casual (CL) or privilege (PL) leave.
"""
import numpy as np
import pandas as pd

from src.config import HOLIDAYS_CSV

FESTIVAL_WINDOW = 30            # days; "no festival nearby" is stored as this value
FALLBACK_FIXED = ["01-26", "05-01", "08-15", "10-02"]   # national days, for years not in the file


def load_holidays(source=HOLIDAYS_CSV) -> pd.DataFrame:
    """Read a holiday file (path or file-like) and validate it."""
    frame = pd.read_csv(source, dtype=str)
    frame.columns = frame.columns.str.strip().str.lower()
    if not {"date", "name"} <= set(frame.columns):
        raise ValueError("Holiday file needs at least the columns: date, name")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", dayfirst=True, format="mixed").dt.normalize()
    if frame["date"].isna().any():
        raise ValueError("Holiday file has unreadable dates (use YYYY-MM-DD).")
    if "scope" not in frame:
        frame["scope"] = "All offices"
    truthy = ["1", "true", "True", "yes", "Yes"]
    if "is_festival" not in frame:
        frame["is_festival"] = "0"
    frame["is_festival"] = frame["is_festival"].fillna("0").astype(str).isin(truthy)
    # A custom calendar without the column is read as a list of closed days.
    frame["is_national"] = (frame["is_national"].fillna("0").astype(str).isin(truthy)
                            if "is_national" in frame else True)
    return frame[["date", "name", "scope", "is_festival", "is_national"]].sort_values("date").reset_index(drop=True)


CLOSED_SCOPES = {
    "national": "National days only (Republic Day, May Day, Independence Day, Gandhi Jayanti)",
    "central_compulsory": "All 14 compulsory Central Government holidays",
    "central_all": "All 17 Central Government holidays (including the Delhi list)",
}


def holiday_dates(holidays: pd.DataFrame, closed_scope: str = "national") -> pd.DatetimeIndex:
    """Dates treated as non-working days under the chosen policy."""
    national = holidays["is_national"]
    if closed_scope == "national":
        keep = holidays[national]
    elif closed_scope == "central_compulsory":
        keep = holidays[national | holidays["scope"].str.lower().str.startswith("all")]
    elif closed_scope == "central_all":
        keep = holidays
    else:
        raise ValueError(f"Unknown closed_scope: {closed_scope}")
    return pd.DatetimeIndex(sorted(set(keep["date"])))


def working_days(start, end, holidays: pd.DataFrame, weekly_off=(6,),
                 closed_scope: str = "national") -> pd.DatetimeIndex:
    """Working days between two dates. weekly_off uses Monday=0 ... Sunday=6."""
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    days = days[~days.dayofweek.isin(list(weekly_off))]
    closed = set(holiday_dates(holidays, closed_scope))
    covered = {d.year for d in holidays["date"]}
    # Years with no holiday data still get the fixed national days.
    fixed = days[[(d.year not in covered) and d.strftime("%m-%d") in FALLBACK_FIXED for d in days]]
    return days[~days.isin(closed) & ~days.isin(fixed)]


def festival_dates(holidays: pd.DataFrame) -> np.ndarray:
    return np.array(sorted(set(holidays.loc[holidays["is_festival"], "date"])), dtype="datetime64[D]")


def festival_gap(dates, holidays: pd.DataFrame) -> pd.DataFrame:
    """Days from each date to the nearest festival holiday (capped at 30).

    festival_known is 0 when the date's year has no holiday data, because "no festival
    nearby" would then be a guess.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    festivals = festival_dates(holidays)
    covered = {d.year for d in holidays["date"]}
    known = dates.dt.year.isin(covered).astype(int)
    if len(festivals) == 0:
        return pd.DataFrame({"festival_gap": FESTIVAL_WINDOW, "festival_known": 0}, index=dates.index)
    values = dates.to_numpy().astype("datetime64[D]")
    gap = np.abs(values[:, None] - festivals[None, :]).min(axis=1).astype(int)
    gap = np.minimum(gap, FESTIVAL_WINDOW)
    return pd.DataFrame({"festival_gap": np.where(known == 1, gap, FESTIVAL_WINDOW),
                         "festival_known": known}, index=dates.index)
