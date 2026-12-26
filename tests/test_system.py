"""Run:  python -m pytest -q"""
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import absenteeism_detection as detect
from src import importer, make_samples
from src.forecast import run_forecast
from src.calendar_india import festival_gap, load_holidays, working_days
from src.config import LEAVE_CATEGORIES, MODEL_CATEGORIES, ROOT
from src.data_preprocessing import (clean_kaggle, load_attendance, load_kaggle,
                                    map_reason_code, validate_attendance)
from src.prediction import load_model, predict_scenario
from src.synthetic_data import generate
from src.train_model import FEATURES, build_spells, run_experiment

APP = str(Path(ROOT) / "app.py")


@pytest.fixture(scope="module")
def register():
    return load_attendance()


def sample(rows):
    base = {"employee_name": "Test", "department": "QA", "leave_start_date": "", "leave_end_date": "",
            "leave_duration_days": "", "recorded_reason": "", "approval_status": "", "leave_category": ""}
    return pd.DataFrame([{**base, **row} for row in rows])


def test_kaggle_cleaning():
    data, log = clean_kaggle(load_kaggle())
    assert log["raw_rows"] == 740 and log["exact_duplicates"] == 34
    assert (data["Absenteeism time in hours"] > 0).all()
    assert set(data["leave_category"]) <= set(LEAVE_CATEGORIES)


def test_reason_mapping():
    assert [map_reason_code(c) for c in (0, 10, 23, 24, 26)] == [
        "Reason Not Recorded", "Sick Leave", "Sick Leave", "Other Leave", "Unapproved Absence"]


def test_synthetic_is_reproducible_labelled_and_complete():
    a, b = generate(n_employees=5), generate(n_employees=5)
    pd.testing.assert_frame_equal(a, b)
    assert a["data_source"].eq("SYNTHETIC DEMO").all()
    full = load_attendance()
    assert set(detect.absences(full)["leave_category"]) == set(LEAVE_CATEGORIES)


def test_kpis_add_up(register):
    for day in register["date"].drop_duplicates().iloc[::50]:
        s = detect.summary(register[register["date"] == day])
        assert s["present"] + s["absent"] == s["total"] == 120
        assert sum(s[b] for b in detect.BUCKETS) == s["absent"]


def test_missing_reason_is_never_guessed():
    frame = validate_attendance(sample([{"date": "2026-01-05", "employee_id": "A1", "attendance_status": "absent"}]))
    assert frame.loc[0, "leave_category"] == "Reason Not Recorded"
    assert detect.summary(frame)["Reason Not Recorded"] == 1


@pytest.mark.parametrize("row", [
    {"date": "not a date", "employee_id": "A1", "attendance_status": "Present"},
    {"date": "2026-01-05", "employee_id": "", "attendance_status": "Present"},
    {"date": "2026-01-05", "employee_id": "A1", "attendance_status": "Maybe"},
    {"date": "2026-01-05", "employee_id": "A1", "attendance_status": "Absent", "leave_category": "Holiday?"},
])
def test_bad_uploads_are_rejected(row):
    with pytest.raises(ValueError):
        validate_attendance(sample([row]))


def test_filters(register):
    day = register["date"].max()
    result = detect.filter_register(register, start=day, end=day, employee_id="demo0001")
    assert len(result) == 1 and result.iloc[0]["employee_id"] == "DEMO0001"
    absent = detect.filter_register(register, departments=["Quality"], statuses=["Absent"])
    assert set(absent["department"]) == {"Quality"} and set(absent["attendance_status"]) == {"Absent"}


def test_percentages(register):
    table = detect.category_summary(register)
    assert table["percent_of_absences"].sum() == pytest.approx(100, abs=0.5)


def test_exports_open_and_block_formulas():
    frame = pd.DataFrame({"name": ["=1+1"], "n": [-3]})
    assert "'=1+1" in detect.to_csv_bytes(frame).decode("utf-8-sig")
    back = pd.read_excel(BytesIO(detect.to_excel_bytes({"Report": frame})))
    assert back.loc[0, "name"] == "'=1+1" and back.loc[0, "n"] == -3


def test_no_leakage_and_history_uses_only_the_past(register):
    assert not set(FEATURES) & {"employee_id", "recorded_reason", "approval_status",
                                "attendance_status", "leave_category"}
    spells = build_spells(register)
    firsts = spells.sort_values("leave_start_date").groupby("employee_id").head(1)
    assert (firsts["prior_spells_90d"] == 0).all() and (firsts["days_since_last"] == 999).all()


def test_model_predicts_only_leave_types():
    bundle = load_model()
    scores = predict_scenario(bundle, "Quality", 0, 10, 2)
    assert set(scores["leave_category"]) == set(MODEL_CATEGORIES)
    assert scores["model_score_pct"].sum() == pytest.approx(100, abs=0.5)


@pytest.mark.parametrize("page", ["Overview", "Leave Analytics", "Leave Reason Classification",
                                  "Employee Search", "Date-wise Report", "Kaggle Data Insights",
                                  "Model Performance"])
def test_every_page_renders(page):
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception


def test_employee_search_flow():
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.sidebar.radio[0].set_value("Employee Search").run()
    app.text_input[0].set_value("demo0007").run()
    assert not app.exception and len(app.dataframe) == 2
    app.text_input[0].set_value("NOPE").run()
    assert not app.exception and app.error


def test_filters_in_app():
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.sidebar.multiselect[0].set_value(["Quality"]).run()
    assert not app.exception and int(app.metric[0].value) < 120


# ------------------------------------------------------------------ holidays and calendar
def test_holiday_file_matches_official_structure():
    holidays = load_holidays()
    for year in (2025, 2026):
        of_year = holidays[holidays["date"].dt.year == year]
        assert (of_year["scope"] == "All offices").sum() == 14       # the 14 compulsory closed holidays
        assert (of_year["scope"] == "Delhi list only").sum() == 3
    diwali = holidays[holidays["name"].str.contains("Diwali")]["date"].dt.strftime("%Y-%m-%d").tolist()
    assert diwali == ["2025-10-20", "2026-11-08"]


def test_only_national_holidays_are_closed_by_default():
    holidays = load_holidays()
    ymd = lambda days: set(days.strftime("%Y-%m-%d"))
    default = ymd(working_days("2025-10-01", "2025-10-31", holidays))
    assert "2025-10-02" not in default                      # Gandhi Jayanti: national, closed
    assert "2025-10-20" in default                          # Diwali: a working day, taken as CL/PL
    assert "2025-10-19" not in default                      # Sunday
    compulsory = ymd(working_days("2025-10-01", "2025-10-31", holidays, closed_scope="central_compulsory"))
    assert "2025-10-20" not in compulsory
    assert len(working_days("2025-10-18", "2025-10-22", holidays, weekly_off=(5, 6))) == 3
    assert "2027-01-26" not in ymd(working_days("2027-01-25", "2027-01-27", holidays))
    for year in (2025, 2026):
        national = holidays[(holidays["date"].dt.year == year) & holidays["is_national"]]
        assert sorted(national["name"].unique()) == ["Independence Day", "Mahatma Gandhi's Birthday",
                                                     "May Day", "Republic Day"]
    assert "2026-05-01" not in ymd(working_days("2026-04-29", "2026-05-03", holidays))   # May Day closed
    assert "2025-05-12" in ymd(working_days("2025-05-10", "2025-05-14", holidays))       # Buddha Purnima open


def test_festival_gap():
    gap = festival_gap(["2025-10-20", "2025-10-23", "2024-03-01"], load_holidays())
    assert gap["festival_gap"].tolist() == [0, 3, 30] and gap["festival_known"].tolist() == [1, 1, 0]


def test_demo_data_respects_leave_quotas(register):
    for year in (2024, 2025, 2026):                      # leave years starting April of each
        table = detect.leave_balance(register, year, {"Casual Leave": 7, "Earned Leave": 25})
        assert (table["Casual Leave used"] <= 7).all() and (table["Earned Leave used"] <= 25).all()


def test_leave_balance_counts_and_flags():
    rows = []
    for day, category, approval in [("2026-01-05", "Casual Leave", "Approved"), ("2026-01-06", "Casual Leave", "Approved"),
                                    ("2026-01-07", "Casual Leave", "Not Approved"), ("2026-01-08", "Earned Leave", "Approved"),
                                    ("2026-01-09", "Earned Leave", "Pending Review")]:
        rows.append({"date": day, "employee_id": "A1", "attendance_status": "Absent",
                     "leave_category": category, "approval_status": approval})
    rows.append({"date": "2026-01-05", "employee_id": "B2", "attendance_status": "Present"})
    frame = validate_attendance(sample(rows))
    assert detect.leave_balance(frame, 2026, {"Casual Leave": 2}).empty          # Jan 2026 is leave year 2025
    table = detect.leave_balance(frame, 2025, {"Casual Leave": 2, "Earned Leave": 5, "Sick Leave": None}
                                 ).set_index("employee_id")
    assert table.loc["A1", "Sick Leave used"] == 0 and "Sick Leave status" not in table
    assert table.loc["A1", "Casual Leave used"] == 2 and table.loc["A1", "Casual Leave status"] == "Limit reached"
    assert table.loc["A1", "Earned Leave used"] == 2 and table.loc["A1", "Earned Leave balance"] == 3
    assert table.loc["B2", "Casual Leave used"] == 0 and table.loc["B2", "Casual Leave status"] == "Within limit"
    over = detect.leave_balance(frame, 2025, {"Casual Leave": 1, "Earned Leave": 5}).set_index("employee_id")
    assert over.loc["A1", "Casual Leave status"] == "Exceeded limit"


def test_synthetic_festival_leave_clusters_near_festivals(register):
    spells = build_spells(register)
    festival = spells[spells["leave_category"] == "Pooja / Festival Vacation"]
    other = spells[spells["leave_category"] == "Casual Leave"]
    assert (festival["festival_gap"] <= 3).mean() > 0.6 > (other["festival_gap"] <= 3).mean() + 0.2


# ------------------------------------------------------------------ importer
def test_header_guessing_handles_unfamiliar_names():
    mapping = importer.guess_mapping(["Pers.No.", "Name of Employee", "Cost Centre", "Absence Type",
                                      "Leave From", "Leave To", "No. of Days", "Approval Status"])
    assert mapping["employee_id"] == "Pers.No." and mapping["department"] == "Cost Centre"
    assert mapping["leave_category"] == "Absence Type" and mapping["leave_start_date"] == "Leave From"
    assert mapping["leave_end_date"] == "Leave To" and mapping["approval_status"] == "Approval Status"
    assert importer.guess_layout(mapping) == "records"


def test_code_suggestions():
    cat = importer.suggest_category
    assert [cat(x) for x in ["CL", "SL", "PL", "LWP", "Leave Without Pay", "", "Unauthorised Absence",
                             "Compensatory Off", "Ganesh Pooja", "Privilege Leave"]] == [
        "Casual Leave", "Sick Leave", "Earned Leave", "Unpaid Leave", "Unpaid Leave", "Reason Not Recorded",
        "Unapproved Absence", "Other Leave", "Pooja / Festival Vacation", "Earned Leave"]
    assert [cat(x) for x in ["APL", "Additional PL", "Provisional Leave"]] == ["Earned Leave"] * 3
    status = importer.suggest_status
    assert [status(x) for x in ["P", "A", "WO", "Absent", "OD", "H", "CL"]] == [
        "Present", "Absent", "Ignore", "Absent", "Present", "Ignore", "Absent"]


@pytest.fixture(scope="module")
def sample_files():
    register = make_samples.sample_register()
    return register, make_samples.leave_records(register), make_samples.daily_attendance(register)


def _read(frame):
    return importer.read_table(frame.to_csv(index=False).encode(), "x.csv")


def test_leave_records_round_trip_recovers_the_original(sample_files):
    original, records, _ = sample_files
    roster = pd.DataFrame({"employee_id": sorted(original["employee_id"].unique()), "employee_name": "",
                           "department": "Not provided"})
    raw = _read(records)
    mapping = importer.guess_mapping(raw.columns)
    mapping["approval_status"] = mapping.pop("attendance_status")
    built, report = importer.build_register(raw, mapping, "records", roster=roster)
    cutoff = original["date"].max()
    built = built[built["date"] <= cutoff]
    original = original[original["date"] >= built["date"].min()]
    assert built["employee_id"].nunique() == 60 and not report.warnings
    a = detect.absences(built).groupby("leave_category").size()
    b = detect.absences(original).groupby("leave_category").size()
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index(), check_names=False)
    assert detect.summary(built[built["date"] == cutoff])["total"] == 60


def test_records_without_roster_warn_about_headcount(sample_files):
    raw = _read(sample_files[1])
    mapping = importer.guess_mapping(raw.columns)
    _, report = importer.build_register(raw, mapping, "records")
    assert any("employee list" in w.lower() for w in report.warnings)


def test_daily_upload_with_codes(sample_files):
    raw = _read(sample_files[2])
    mapping = importer.guess_mapping(raw.columns)
    built, report = importer.build_register(raw, mapping, "daily")
    assert set(built["attendance_status"]) == {"Present", "Absent"}      # WO rows were ignored
    assert built["data_source"].eq("UPLOADED FILE (not verified)").all()
    assert set(detect.absences(built)["leave_category"]) <= set(LEAVE_CATEGORIES)
    spells = build_spells(built)                                           # no start dates: derived from runs
    assert spells["leave_duration_days"].sum() == len(detect.absences(built))


def test_missing_columns_and_assumptions():
    raw = pd.DataFrame({"Emp": ["1.0", "2"], "Dt": ["05/01/2026", "05/01/2026"], "St": ["A", "P"]})
    mapping = {"employee_id": "Emp", "date": "Dt", "attendance_status": "St"}
    built, report = importer.build_register(raw, mapping, "daily")
    assert built.loc[built["attendance_status"] == "Absent", "leave_category"].iloc[0] == "Reason Not Recorded"
    assert sorted(built["employee_id"]) == ["1", "2"]                      # "1.0" from Excel becomes "1"
    assert any("No leave-type column" in n for n in report.notes)


def test_unreadable_dates_and_missing_required_fields_are_rejected():
    raw = pd.DataFrame({"Emp": ["1", "2"], "Dt": ["garbage", "worse"], "St": ["A", "P"]})
    with pytest.raises(ValueError, match="dates"):
        importer.build_register(raw, {"employee_id": "Emp", "date": "Dt", "attendance_status": "St"}, "daily")
    with pytest.raises(ValueError, match="map these columns"):
        importer.build_register(raw, {"employee_id": "Emp"}, "daily")


def test_reading_excel_semicolons_and_leading_zeros():
    frame = pd.DataFrame({"Emp No": ["00123"], "Leave Type": ["CL"]})
    buffer = BytesIO()
    frame.to_excel(buffer, index=False)
    assert importer.read_table(buffer.getvalue(), "a.xlsx")["Emp No"].iloc[0] == "00123"
    assert importer.read_table(b"Emp No;Leave Type\n00123;CL\n", "a.csv")["Emp No"].iloc[0] == "00123"


# ------------------------------------------------------------------ model on uploaded data
def test_model_trains_on_imported_data_and_refuses_tiny_files(sample_files):
    original, records, _ = sample_files
    raw = _read(records)
    mapping = importer.guess_mapping(raw.columns)
    mapping["approval_status"] = mapping.pop("attendance_status")
    built, _ = importer.build_register(raw, mapping, "records")
    table, best, bundle, info = run_experiment(built)
    assert set(info["classes"]) <= set(MODEL_CATEGORIES) and len(info["classes"]) >= 2
    assert table.loc[best, "accuracy"] >= 0 and info["test_rows"] >= 10
    scores = predict_scenario(bundle, bundle["departments"][0], 0, 5, 1, festival_gap=2)
    assert scores["model_score_pct"].sum() == pytest.approx(100, abs=0.5)
    with pytest.raises(ValueError, match="labelled leave spells"):
        run_experiment(built[built["employee_id"].isin(built["employee_id"].unique()[:2])])


# ------------------------------------------------------------------ app with uploaded data
@pytest.fixture(scope="module")
def imported_state(sample_files):
    original, records, _ = sample_files
    raw = _read(records)
    mapping = importer.guess_mapping(raw.columns)
    mapping["approval_status"] = mapping.pop("attendance_status")
    built, report = importer.build_register(raw, mapping, "records")
    return {"register": built, "report": report, "filename": "test_upload.csv",
            "model": run_experiment(built), "model_error": None}


@pytest.mark.parametrize("page", ["Overview", "Data Import", "Leave Analytics", "Leave Reason Classification",
                                  "Leave Balance", "Forecast", "Employee Search", "Date-wise Report",
                                  "Model Performance"])
def test_pages_render_with_uploaded_data(page, imported_state):
    app = AppTest.from_file(APP, default_timeout=120)
    app.session_state["imported"] = imported_state
    app.run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception
    assert any("test_upload.csv" in s.value for s in app.sidebar.success)


def test_festival_remarks_reclassify_only_casual_and_earned_type_leave():
    raw = pd.DataFrame({
        "Emp": ["1", "2", "3", "4", "5"], "Type": ["CL", "PL", "SL", "CL", "LWP"],
        "From": ["05/01/2026"] * 5, "To": ["05/01/2026"] * 5,
        "Remarks": ["Diwali pooja at home", "Ganesh festival", "fever, Diwali week", "family function", "Eid"]})
    mapping = {"employee_id": "Emp", "leave_category": "Type", "leave_start_date": "From",
               "leave_end_date": "To", "recorded_reason": "Remarks"}
    off, _ = importer.build_register(raw, mapping, "records")
    on, report = importer.build_register(raw, mapping, "records", festival_from_remarks=True)
    categories = lambda r: dict(zip(detect.absences(r)["employee_id"], detect.absences(r)["leave_category"]))
    assert categories(off)["1"] == "Casual Leave"
    assert categories(on) == {"1": "Pooja / Festival Vacation", "2": "Pooja / Festival Vacation",
                              "3": "Sick Leave", "4": "Casual Leave", "5": "Unpaid Leave"}
    assert any("2 rows" in n for n in report.notes)


# ------------------------------------------------------------------ forecast
def test_forecast_dates_follow_the_working_calendar(register):
    result = run_forecast(register, horizon=12)
    days = result["forecast"]["date"]
    assert len(days) == 12 and days.is_monotonic_increasing
    assert 6 not in days.dt.dayofweek.tolist() and result["weekly_off"] == (6,)       # no Sundays
    assert pd.Timestamp("2026-12-25") in set(days)                                    # Christmas is a working day
    f = result["forecast"]
    assert ((f["low"] <= f["expected_absent"]) & (f["expected_absent"] <= f["high"])).all()
    assert (f["low"] >= 0).all() and (f["high"] <= result["headcount"]).all()
    scores = result["scores"]
    assert {"Ridge regression", "Random Forest"} <= set(scores["model"]) and (scores["chosen"] == "yes").sum() == 1
    assert sum(m.startswith("Baseline") for m in scores["model"]) == 2


def test_forecast_skips_closed_national_days(register):
    shifted = register[register["date"] <= "2026-04-28"]
    result = run_forecast(shifted, horizon=6)
    assert pd.Timestamp("2026-05-01") not in set(result["forecast"]["date"])          # May Day closed


def test_forecast_refuses_short_history(register):
    with pytest.raises(ValueError, match="working days"):
        run_forecast(register[register["date"] < "2025-03-01"])


def test_theme_css_and_chart_modes():
    from src import theme, visualizations as viz
    for mode in ("light", "dark"):
        text = theme.css(mode)
        assert "$" not in text and "prefers-reduced-motion" in text
    assert theme.greeting(9) == "Good morning" and theme.greeting(13) == "Good afternoon" and theme.greeting(20) == "Good evening"
    viz.set_mode("dark")
    assert viz.T["main"] != viz._MODES["light"]["main"]
    viz.set_mode("light")
    assert viz.T["main"] == viz._MODES["light"]["main"]


def test_attendance_cluster_groups_every_row_once(register):
    from src import absenteeism_detection as detect
    cluster = detect.attendance_cluster(register)
    assert cluster.notna().all() and set(cluster.astype(str)) <= set(detect.CLUSTERS)
    present = register["attendance_status"] == "Present"
    assert (cluster[present].astype(str) == "Present").all()
    s = detect.summary(register)
    counts = cluster.value_counts()
    assert counts["Present"] == s["present"]
    assert counts["Absent: approved"] == s["Approved Leave"]
    assert counts["Absent: not approved"] == s["Unapproved Absence"] + s["Reason Not Recorded"]
    assert counts["Absent: approval pending"] == s["Approval Pending"]
    assert counts.sum() == len(register)


def test_cluster_table_and_filter(register):
    from src import absenteeism_detection as detect
    frame = detect.with_cluster(register)
    assert detect.with_cluster(frame) is frame
    grid = detect.cluster_table(frame)
    assert list(grid.columns) == detect.CLUSTERS and int(grid.to_numpy().sum()) == len(frame)
    only = detect.filter_register(frame, clusters=["Absent: not approved"])
    assert set(only["attendance_cluster"].astype(str)) == {"Absent: not approved"}


def test_cluster_chart_builds(register):
    from src import absenteeism_detection as detect, visualizations as viz
    grid = detect.cluster_table(detect.with_cluster(register))
    for percent in (False, True):
        figure = viz.cluster_columns(grid, "t", percent)
        assert len(figure.data) == 4 and figure.layout.barmode == "group"
