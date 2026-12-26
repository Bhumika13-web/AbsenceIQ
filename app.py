"""AI-Based Employee Absenteeism Detection and Leave Reason Classification System.

Run:  streamlit run app.py
"""
import hashlib
import html
import re
from datetime import datetime
from io import BytesIO

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src import absenteeism_detection as detect
from src import importer
from src import theme, train_model
from src import visualizations as viz
from src.calendar_india import CLOSED_SCOPES, load_holidays
from src.config import (APP_NAME, APP_TAGLINE, ATTENDANCE_COLUMNS, FIGURES_DIR, LEAVE_CATEGORIES, REPORTS_DIR,
                        SAMPLE_DIR, SYNTHETIC_LABEL)
from src.data_preprocessing import clean_kaggle, load_attendance, load_kaggle
from src.forecast import run_forecast
from src.prediction import load_model, predict_scenario

st.set_page_config(page_title=f"{APP_NAME} | {APP_TAGLINE}", page_icon=":material/groups:", layout="wide")
MODE = "dark" if st.context.theme.type == "dark" else "light"
viz.set_mode(MODE)
st.markdown(theme.css(MODE), unsafe_allow_html=True)


def md_escape(text) -> str:
    """Show text from a user's file literally, never as Markdown (links, images, formatting)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$:&])", r"\\\1", str(text))


@st.cache_data
def demo_register():
    return detect.with_cluster(load_attendance())


@st.cache_data
def read_upload(content: bytes, name: str):
    return importer.read_table(content, name)


@st.cache_data
def kaggle_records():
    return clean_kaggle(load_kaggle())


@st.cache_resource
def model_bundle():
    return load_model()


def kpis(items, per_row=4, height="content"):
    """Metric cards. Each item is (label, value) or (label, value, options for st.metric)."""
    for i in range(0, len(items), per_row):
        for column, (label, value, *extra) in zip(st.columns(per_row), items[i:i + per_row]):
            column.metric(label, value, border=True, height=height, **(extra[0] if extra else {}))


def change(now, before, day, unit="", inverse=True, decimals=0):
    """st.metric options showing the change since the previous working day."""
    if before is None:
        return {}
    diff = round(now - before, decimals)
    if diff == 0:
        return {"delta": f"No change vs {day:%d %b}", "delta_color": "off", "delta_arrow": "off"}
    color = "off" if inverse is None else "inverse" if inverse else "normal"
    return {"delta": f"{diff:+.{decimals}f}{unit} vs {day:%d %b}", "delta_color": color}


def chart(figure):
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


LABELS = {"employee_id": "Employee ID", "employee_name": "Employee", "leave_category": "Leave category",
          "attendance_status": "Status", "attendance_cluster": "Cluster", "approval_status": "Approval", "recorded_reason": "Recorded reason",
          "leave_start_date": "Leave start", "leave_end_date": "Leave end", "leave_duration_days": "Days",
          "absence_days": "Absence days", "percent_of_absences": "% of absences",
          "absence_rate_pct": "Absence rate %", "availability_pct": "Availability %",
          "scheduled_days": "Scheduled days", "absent_days": "Absent days", "data_source": "Data source",
          "expected_absent": "Expected absent", "expected_rate_pct": "Expected rate %", "low": "Low", "high": "High",
          "model_score_pct": "Model score %", "cv_f1_macro_train": "CV macro F1 (train)", "f1_macro": "Macro F1",
          "f1_weighted": "Weighted F1", "precision_macro": "Macro precision", "recall_macro": "Macro recall"}
DATE_COLUMNS = ["date", "leave_start_date", "leave_end_date"]


def table(frame):
    if {"attendance_status", "attendance_cluster"} <= set(frame.columns):   # show the cluster next to the status
        columns = [c for c in frame.columns if c != "attendance_cluster"]
        columns.insert(columns.index("attendance_status") + 1, "attendance_cluster")
        frame = frame[columns]
    config = {}
    for column in frame.columns:
        if not isinstance(column, str):
            continue
        label = LABELS.get(column) or (column.replace("_", " ").capitalize() if column.islower() else column)
        config[column] = (st.column_config.DateColumn(label, format="DD MMM YYYY") if column in DATE_COLUMNS
                          else st.column_config.Column(label))
    st.dataframe(frame, width="stretch", hide_index=True, column_config=config)


def downloads(frame, name, extra_sheets=None, key=""):
    left, right, _ = st.columns([1, 1, 2])
    left.download_button("Download CSV", detect.to_csv_bytes(frame), f"{name}.csv", "text/csv",
                         key=f"csv{key}", icon=":material/download:", width="stretch")
    sheets = {"Report": frame, **(extra_sheets or {})}
    right.download_button("Download Excel", detect.to_excel_bytes(sheets), f"{name}.xlsx",
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                          key=f"xlsx{key}", icon=":material/table_view:", width="stretch")


def strip(kind: str, html_text: str):
    st.markdown(f'<div class="strip {kind}">{html_text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
PAGES = ["Overview", "Leave Analytics", "Leave Reason Classification", "Leave Balance", "Forecast",
         "Employee Search", "Date-wise Report", "Data Import", "Kaggle Data Insights", "Model Performance"]
ICONS = {"Overview": ":material/dashboard:", "Leave Analytics": ":material/bar_chart:",
         "Leave Reason Classification": ":material/category:", "Leave Balance": ":material/event_available:",
         "Forecast": ":material/trending_up:", "Employee Search": ":material/person_search:",
         "Date-wise Report": ":material/calendar_month:", "Data Import": ":material/upload_file:",
         "Kaggle Data Insights": ":material/database:", "Model Performance": ":material/model_training:"}
SUBTITLES = {
    "Overview": "Who is absent on a chosen day, and how the selected period looks.",
    "Leave Analytics": "Where absence days go: by leave type, department, month and weekday.",
    "Leave Reason Classification": "The reason HR recorded for each absence, with counts and shares. "
                                   "Nothing is predicted for individuals.",
    "Leave Balance": "Sick, casual and privilege leave used against the yearly limits (April to March).",
    "Forecast": "How many employees are expected to be absent on the next working days.",
    "Employee Search": "Look up one employee's record for a date, and their leave history.",
    "Date-wise Report": "The full attendance report for one date. Filter it and download it.",
    "Data Import": "Upload an HR export, check the matches, and analyse it. Nothing leaves this computer.",
    "Kaggle Data Insights": "What the real public dataset contains, and which leave categories it supports.",
    "Model Performance": "How well the leave-type classifiers perform, and why they are not used for HR decisions.",
}
USES_FILTERS = {"Overview": True, "Leave Analytics": True, "Leave Reason Classification": True,
                "Leave Balance": False, "Forecast": False, "Date-wise Report": False}   # page -> uses the period

st.sidebar.markdown(f'<div class="brand"><div class="mark">AI</div><div><div class="name">{html.escape(APP_NAME)}</div>'
                   f'<div class="tag">{html.escape(APP_TAGLINE)}<br>Tata Motors internship project</div></div></div>',
                   unsafe_allow_html=True)
if "user_name" not in st.session_state:   # survives the reload made by the appearance switch
    st.session_state["user_name"] = str(st.query_params.get("name", ""))[:40]


def remember_name():
    if st.session_state.get("user_name", "").strip():
        st.query_params["name"] = st.session_state["user_name"].strip()[:40]
    else:
        st.query_params.pop("name", None)


user_name = " ".join(str(st.session_state.get("user_name", "")).split())[:40]
greeting_word = theme.greeting(datetime.now().hour)
st.sidebar.markdown(f'<div class="hello"><span class="wave">&#128075;</span> {greeting_word}, '
                    f'<b>{html.escape(user_name) if user_name else "there"}</b></div>', unsafe_allow_html=True)
with st.sidebar.expander("Your name and appearance", icon=":material/palette:"):
    st.text_input("Your name", key="user_name", placeholder="Shown in the greeting", max_chars=40,
                  on_change=remember_name)
    current_theme = "Dark" if MODE == "dark" else "Light"
    choice = st.segmented_control("Appearance", ["Light", "Dark", "Auto"], default=current_theme, key="appearance",
                                  help="Light, dark, or follow this computer's setting.")
    if choice and choice != st.session_state.get("appearance_done", current_theme):
        if st.session_state.get("imported") and not st.session_state.get("appearance_ok"):
            st.warning("Changing the appearance reloads the page. Your uploaded file is not stored anywhere, so you "
                       "would have to analyse it again.")
            if st.button("Change anyway", icon=":material/refresh:"):
                st.session_state["appearance_ok"] = True
                st.rerun()
        else:
            st.session_state["appearance_done"] = choice
            st.session_state.pop("appearance_ok", None)
            target = {"Light": "Light", "Dark": "Dark", "Auto": "System"}[choice]
            components.html("<script>const w=window.parent;"
                            "w.localStorage.setItem('stActiveTheme-'+w.location.pathname+'-v2',JSON.stringify('"
                            + target + "'));w.location.reload();</script>", height=0)
page = st.sidebar.radio("Navigation", PAGES, format_func=lambda p: f"{ICONS[p]} {p}", label_visibility="collapsed")

imported = st.session_state.get("imported")
register = imported["register"] if imported else demo_register()
st.sidebar.divider()
if imported:
    st.sidebar.success(f"Using your uploaded file: {imported['filename']}", icon=":material/upload_file:")
    if st.sidebar.button("Switch back to demo data", icon=":material/undo:"):
        st.session_state.pop("imported", None)
        st.rerun()
else:
    st.sidebar.info("Using synthetic demo data. Upload your own on the Data Import page.", icon=":material/science:")

first, last = register["date"].min().date(), register["date"].max().date()
all_departments = sorted(register["department"].unique())
period_key = f"flt_period-{first}-{last}"
st.sidebar.markdown("**Filters**")
departments = st.sidebar.multiselect("Department", all_departments, placeholder="All departments", key="flt_departments")
period = st.sidebar.date_input("Analysis period", (first, last), min_value=first, max_value=last, key=period_key)


def reset_filters():
    st.session_state["flt_departments"] = []
    st.session_state[period_key] = (first, last)


st.sidebar.button("Reset filters", on_click=reset_filters, icon=":material/filter_alt_off:")
start, end = (period if len(period) == 2 else (period[0], last))
scoped = detect.filter_register(register, departments=departments)
in_period = detect.filter_register(scoped, start=start, end=end)
is_demo = register["data_source"].eq(SYNTHETIC_LABEL).all()


def page_header():
    if page == "Overview":
        who = html.escape(user_name) if user_name else "there"
        source = "Synthetic demo data" if is_demo else f"Your file: {html.escape(imported['filename'])}"
        st.markdown(
            f'<div class="hero"><h2>{greeting_word}, {who}!</h2>'
            f'<p>{datetime.now():%A, %d %B %Y}. Here is how attendance looks across your workforce.</p>'
            f'<div class="chips"><span class="chip"><span class="live"></span>{source}</span>'
            f'<span class="chip">{register["employee_id"].nunique():,} employees</span>'
            f'<span class="chip">{first:%d %b %Y} to {last:%d %b %Y}</span></div></div>', unsafe_allow_html=True)
    else:
        st.title(page)
        st.markdown(f'<p class="subtitle">{html.escape(SUBTITLES[page])}</p>', unsafe_allow_html=True)
    if page == "Kaggle Data Insights":
        strip("real", "<b>REAL PUBLIC DATA</b> &mdash; 'Absenteeism at work' (UCI / Kaggle), a courier company in "
                      "Brazil, 2007-2010. Not Tata Motors data.")
    elif page == "Data Import":
        pass
    elif page == "Model Performance":
        strip("model", "Results from public, synthetic or your uploaded data. Never used for HR decisions.")
    elif is_demo:
        strip("demo", "<b>SYNTHETIC DEMO DATA</b> &mdash; invented employees and records. "
                      "Not Tata Motors data and not any real person.")
    else:
        name = html.escape(imported["filename"]) if imported else "attendance file"
        strip("upload", f"<b>YOUR UPLOADED FILE</b> &mdash; {name}. Processed in memory only; nothing is saved. "
                        "Handle it under your organisation's data policy.")
    if page in USES_FILTERS:
        parts = ["Departments: " + (", ".join(departments) if departments else "all")]
        if USES_FILTERS[page]:
            parts.append(f"Period: {start:%d %b %Y} to {end:%d %b %Y}")
        st.caption(":material/filter_alt: " + "  \u00b7  ".join(parts))


page_header()
if page in USES_FILTERS and in_period.empty:
    st.info("No records match the selected department and period. Use **Reset filters** in the sidebar.")
    st.stop()

# ---------------------------------------------------------------- pages
if page == "Overview":
    if is_demo:
        with st.expander("New here? How to use this dashboard", icon=":material/help:"):
            st.markdown("1. **Look around** with the demo data: pick a snapshot date, then try the other pages.\n"
                        "2. **Use your own file** on *Data Import*: upload, check the column and code matches, "
                        "press Analyse.\n"
                        "3. **Filter** by department and period in the sidebar; **download** any report as CSV or Excel.\n"
                        "4. The reasons shown are the ones HR **recorded**. Nothing is guessed about any person.")
    dates = sorted(scoped["date"].dt.date.unique(), reverse=True)
    pick, _ = st.columns([2, 3])
    day = pick.selectbox("Snapshot date", dates, format_func=lambda d: f"{d:%A, %d %B %Y}")
    previous = dates[dates.index(day) + 1] if dates.index(day) + 1 < len(dates) else None
    snapshot = detect.filter_register(scoped, start=day, end=day)
    s = detect.summary(snapshot)
    ps = detect.summary(detect.filter_register(scoped, start=previous, end=previous)) if previous else None
    before = lambda key: ps[key] if ps else None
    history = scoped[scoped["date"].dt.date <= day]
    daily = history["attendance_status"].eq("Absent").groupby(history["date"]).agg(["size", "sum"]).tail(30)
    kpis([("Total employees", s["total"], {**change(s["total"], before("total"), previous, inverse=None),
                                           "help": "Employees on the register for this date."}),
          ("Present", s["present"], {**change(s["present"], before("present"), previous, inverse=False),
                                     "chart_data": (daily["size"] - daily["sum"]).tolist(), "chart_type": "line"}),
          ("Absent", s["absent"], {**change(s["absent"], before("absent"), previous),
                                   "chart_data": daily["sum"].tolist(), "chart_type": "area",
                                   "help": "Approved + unapproved + reason not recorded + pending."}),
          ("Absenteeism", f"{s['rate']:.1f}%", {**change(s["rate"], ps["rate"] if ps else None, previous, " pts",
                                                         decimals=1),
                                               "chart_data": (100 * daily["sum"] / daily["size"]).tolist(),
                                               "chart_type": "line"})], height=215)
    kpis([("Approved leave", s["Approved Leave"], {**change(s["Approved Leave"], before("Approved Leave"), previous,
                                                          inverse=None), "help": "Absent with approved leave."}),
          ("Unapproved absence", s["Unapproved Absence"],
           {**change(s["Unapproved Absence"], before("Unapproved Absence"), previous),
            "help": "Absent with no approved leave, or approval refused."}),
          ("Reason not recorded", s["Reason Not Recorded"],
           {**change(s["Reason Not Recorded"], before("Reason Not Recorded"), previous),
            "help": "Absent, and HR has no reason on record. Never guessed."}),
          ("Approval pending", s["Approval Pending"],
           {**change(s["Approval Pending"], before("Approval Pending"), previous, inverse=None),
            "help": "Leave recorded but not yet approved."})])
    who, clusters, trends = st.tabs([":material/groups: Who is absent", ":material/stacked_bar_chart: Attendance clusters",
                                     ":material/show_chart: Period trends"])
    with who:
        absent_now = detect.absences(snapshot)[["employee_id", "employee_name", "department", "leave_category",
                                                "approval_status"]]
        if absent_now.empty:
            st.success("Everyone on the register was present on this date.", icon=":material/check_circle:")
        else:
            chosen = st.multiselect("Filter by leave category", sorted(absent_now["leave_category"].unique()),
                                    placeholder="All categories")
            shown = absent_now[absent_now["leave_category"].isin(chosen)] if chosen else absent_now
            st.caption(f"{len(shown)} of {len(absent_now)} absent employees shown.")
            table(shown)
            downloads(shown, f"absent_{day}", key="overview")
    with clusters:
        st.caption("Every employee is in one cluster: **present**, **absent with approved leave** (authorised), "
                   "**absent without approval** (refused, unapproved, or no reason recorded) or **absent with approval "
                   "still pending**.")
        view, shown_as = st.columns(2)
        scope = view.segmented_control("Show", ["Snapshot date", "Analysis period"], default="Snapshot date",
                                       key="cluster_scope")
        percent = shown_as.segmented_control("As", ["Number", "Share (%)"], default="Number",
                                             key="cluster_as") == "Share (%)"
        rows, unit, label = ((snapshot, "Employees", f"{day:%d %b %Y}") if scope != "Analysis period" else
                             (in_period, "Employee-days", f"{start:%d %b %Y} to {end:%d %b %Y}"))
        grid = detect.cluster_table(rows)
        total = grid.sum()
        cards = st.columns(4)
        for card, name in zip(cards, detect.CLUSTERS):
            card.metric(name, f"{int(total[name]):,}", border=True,
                        help=f"{unit.lower()} in this cluster, {label}. Share: {100 * total[name] / max(total.sum(), 1):.1f}%")
        chart(viz.cluster_columns(grid, f"Attendance clusters by department ({label})", percent, unit))
        grid_view = grid.copy()
        grid_view["Total"] = grid_view.sum(axis=1)
        table(grid_view.reset_index())
        downloads(grid_view.reset_index(), f"attendance_clusters_{label.replace(' ', '_')}", key="clusters")
    with trends:
        p = detect.summary(in_period)
        st.caption(f"{start:%d %b %Y} to {end:%d %b %Y}: {p['absent']:,} absent employee-days out of "
                   f"{p['total']:,} scheduled ({p['rate']:.2f}%). Includes approved, planned leave.")
        left, right = st.columns(2)
        with left:
            chart(viz.monthly_line(detect.monthly_trend(in_period)))
        with right:
            chart(viz.department_bar(detect.department_availability(in_period)))

elif page == "Leave Analytics":
    if detect.absences(in_period).empty:
        st.info("No absences in this selection.")
        st.stop()
    summary = detect.category_summary(in_period)
    days = dict(zip(summary["leave_category"], summary["absence_days"]))
    st.caption("Absence days in the selected period, by recorded leave category.")
    kpis([(name, f"{days[name]:,}") for name in LEAVE_CATEGORIES])
    mix, trend, dept = st.tabs([":material/pie_chart: Reasons", ":material/show_chart: Trends",
                                ":material/apartment: Departments"])
    with mix:
        left, right = st.columns(2)
        with left:
            chart(viz.reason_pie(summary))
        with right:
            chart(viz.department_bar(detect.department_availability(in_period)))
    with trend:
        chart(viz.monthly_line(detect.monthly_trend(in_period)))
        chart(viz.weekday_heatmap(detect.weekday_pattern(in_period)))
    with dept:
        chart(viz.department_comparison(detect.department_distribution(in_period)))
        st.subheader("Workforce availability by department")
        table(detect.department_availability(in_period))

elif page == "Leave Reason Classification":
    if detect.absences(in_period).empty:
        st.info("No absences in this selection.")
        st.stop()
    summary = detect.category_summary(in_period)
    distribution = detect.department_distribution(in_period)
    trends = detect.monthly_by_category(in_period)
    by_category, by_department, by_month = st.tabs([":material/list: Category summary",
                                                    ":material/apartment: By department",
                                                    ":material/calendar_month: By month"])
    with by_category:
        left, right = st.columns([3, 2])
        with left:
            table(summary)
            st.caption("An employee can appear in several categories, so employee counts do not add up to the headcount.")
        with right:
            chart(viz.reason_pie(summary))
    with by_department:
        st.caption("Absence days per department and leave category.")
        table(distribution.reset_index())
    with by_month:
        chart(viz.monthly_category_bar(trends))
    downloads(summary, f"leave_classification_{start}_{end}",
              {"By department": distribution.reset_index(), "By month": trends.reset_index()})

elif page == "Leave Balance":
    st.caption("Approved and pending days count; rejected leave does not. Carry-forward, encashment and opening "
               "balances are not in the data, so this compares one year's usage with the yearly limit only.")
    leave_years = sorted(detect.leave_year(scoped["date"]).unique(), reverse=True)
    year = st.selectbox("Leave year", leave_years, format_func=lambda y: f"April {y} to March {y + 1}")
    c1, c2, c3, c4 = st.columns(4)
    cl_limit = c1.number_input("Casual Leave (CL) days per year", 0, 60, 7)
    pl_limit = c2.number_input("Privilege Leave (PL) days per year", 0, 90, 15)
    apl_limit = c3.number_input("Additional PL days per year", 0, 90, 10)
    sl_limit = c4.number_input("Sick Leave (SL) days per year (0 = no limit known)", 0, 90, 0)
    entitlements = {"Casual Leave": int(cl_limit), "Earned Leave": int(pl_limit + apl_limit),
                    "Sick Leave": int(sl_limit) or None}
    st.caption("PL and additional PL are both recorded as 'Earned Leave', so they are checked against their total "
               f"({int(pl_limit + apl_limit)} days). Check with HR that every employee gets the additional PL. "
               "The SL limit is not set until you enter it.")
    year_rows = scoped[detect.leave_year(scoped["date"]) == year]
    if year_rows["date"].max() < pd.Timestamp(year + 1, 3, 25) or year_rows["date"].min() > pd.Timestamp(year, 4, 7):
        st.warning(f"The data covers {year_rows['date'].min():%d %b %Y} to {year_rows['date'].max():%d %b %Y}, "
                   f"not the whole leave year (April {year} to March {year + 1}), so days used are understated.")
    balance = detect.leave_balance(scoped, year, entitlements)
    cards = [("Employees tracked", len(balance)),
             ("CL limit reached", int((balance["Casual Leave status"] == "Limit reached").sum())),
             ("CL limit exceeded", int((balance["Casual Leave status"] == "Exceeded limit").sum())),
             ("PL limit reached or exceeded", int((balance["Earned Leave status"] != "Within limit").sum()))]
    if entitlements["Sick Leave"]:
        cards.append(("SL limit reached or exceeded", int((balance["Sick Leave status"] != "Within limit").sum())))
    else:
        cards.append(("Employees with any SL", int((balance["Sick Leave used"] > 0).sum())))
    kpis(cards)
    left, right = st.columns(2)
    with left:
        chart(viz.usage_histogram(balance, "Casual Leave used", f"CL days used (limit {cl_limit})"))
    with right:
        chart(viz.usage_histogram(balance, "Earned Leave used", f"PL days used (limit {pl_limit + apl_limit})"))
    flag = st.multiselect("Show only", ["CL limit reached or exceeded", "PL limit reached or exceeded"])
    shown = balance
    if "CL limit reached or exceeded" in flag:
        shown = shown[shown["Casual Leave status"] != "Within limit"]
    if "PL limit reached or exceeded" in flag:
        shown = shown[shown["Earned Leave status"] != "Within limit"]
    table(shown)
    downloads(shown, f"leave_balance_April_{year}_to_March_{year + 1}")

elif page == "Forecast":
    st.caption("All leave types together, for the departments selected in the sidebar. Built from daily totals "
               "only, so it says nothing about any individual. It includes planned leave.")
    c1, c2 = st.columns(2)
    horizon = c1.slider("Working days to forecast", 5, 14, 10)
    closed_scope = c2.selectbox("Closed days", list(CLOSED_SCOPES), format_func=CLOSED_SCOPES.get, index=0)
    try:
        forecast = run_forecast(scoped, horizon, closed_scope=closed_scope)
    except ValueError as error:
        st.info(str(error))
        st.stop()
    table_f, best = forecast["forecast"], forecast["best"]
    first_day = table_f.iloc[0]
    kpis([("Employees (latest day)", forecast["headcount"]),
          (f"Expected absent {first_day['date']:%a %d %b}", f"{first_day['expected_absent']:.0f}"),
          ("Likely range (about 80%)", f"{first_day['low']:.0f} to {first_day['high']:.0f}"),
          (f"Average, next {horizon} days", f"{table_f['expected_absent'].mean():.1f}")])
    chart(viz.forecast_chart(forecast["history"], table_f, forecast["headcount"]))
    if forecast["beats_baseline"]:
        st.success(f"Chosen method: **{best}**. On the last {forecast['test_days']} working days it was at least as "
                   "accurate as the simple baselines.")
    else:
        st.warning(f"Chosen method: **{best}**. On the last {forecast['test_days']} working days it was **not better "
                   "than a simple baseline**, so treat this as a rough estimate. Small workforces and short histories "
                   "make daily absence counts mostly noise.")
    plan, accuracy = st.tabs([":material/event: Day by day", ":material/fact_check: How accurate was it?"])
    with plan:
        table(table_f)
        downloads(table_f, "absence_forecast", {"Backtest": forecast["scores"]})
    with accuracy:
        st.caption("Tested on the last 20% of days, which the model never saw. MAE = average miss in number of "
                   "people. WAPE = total miss as a share of total absences. Lower is better. The range comes from "
                   "the same held-out errors, so it is approximate.")
        table(forecast["scores"])

elif page == "Employee Search":
    ids = sorted(register["employee_id"].unique())
    left, right = st.columns(2)
    query = left.text_input("Employee ID", placeholder=f"For example {ids[0]}").strip()
    day = right.date_input("Attendance on", last, min_value=first, max_value=last)
    if not query:
        st.info("Enter an Employee ID to see the record. It is not case sensitive.", icon=":material/person_search:")
        st.stop()
    match = register[register["employee_id"].str.upper() == query.upper()]
    if match.empty:
        near = [i for i in ids if query.upper() in i.upper()][:10]
        st.error("No employee with that ID." + (f" Did you mean: {', '.join(near)}?" if near else ""))
        st.stop()
    person = match.sort_values("date").iloc[-1]
    record = detect.employee_record(register, query, day)

    def show(value):
        if pd.isna(value) or value == "":
            return "-"
        if isinstance(value, pd.Timestamp):
            return f"{value:%d %b %Y}"
        return str(int(value)) if isinstance(value, float) else str(value)

    fields = {"Employee ID": person["employee_id"], "Employee Name": person["employee_name"],
              "Department": person["department"] if record is None else record["department"]}
    labels = [("Attendance Status", "attendance_status"), ("Attendance Cluster", "attendance_cluster"),
              ("Leave Category", "leave_category"),
              ("Leave Start Date", "leave_start_date"), ("Leave End Date", "leave_end_date"),
              ("Leave Duration (working days)", "leave_duration_days"),
              ("Recorded Leave Reason", "recorded_reason"), ("Approval Status", "approval_status")]
    for label, column in labels:
        fields[label] = "No record for this date" if record is None else show(record[column])
    details = pd.DataFrame({"Field": fields.keys(), "Value": [str(v) for v in fields.values()]})
    status_now = "No record for this date" if record is None else str(record["attendance_status"])
    badge = {"Present": "green", "Absent": "orange"}.get(status_now, "gray")
    with st.container(border=True):
        st.markdown(f"### {md_escape(fields['Employee Name'])}  :{badge}-badge[{status_now}]")
        st.caption(f"{md_escape(fields['Employee ID'])}  \u00b7  {md_escape(fields['Department'])}  \u00b7  "
                   f"{day:%A, %d %B %Y}")
        table(details)
    st.subheader("Leave history (all recorded dates)")
    history = detect.leave_history(register, query)
    table(history)
    downloads(history, f"leave_history_{person['employee_id']}")

elif page == "Date-wise Report":
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        day = c1.date_input("Date", last, min_value=first, max_value=last)
        employee = c2.text_input("Employee ID contains")
        status = c3.multiselect("Attendance status", ["Present", "Absent"], placeholder="All")
        c4, c5 = st.columns(2)
        categories = c4.multiselect("Leave category", LEAVE_CATEGORIES, placeholder="All")
        cluster_pick = c5.multiselect("Attendance cluster", detect.CLUSTERS, placeholder="All")
    whole_day = detect.filter_register(scoped, start=day, end=day)
    if whole_day.empty:
        st.info("No attendance was recorded on this date (weekly off, holiday or no data).")
        st.stop()
    s = detect.summary(whole_day)
    kpis([("Total Employees", s["total"]), ("Present", s["present"]), ("Absent", s["absent"]),
          ("Absenteeism", f"{s['rate']:.1f}%"), ("On Approved Leave", s["Approved Leave"]),
          ("Unapproved Absence", s["Unapproved Absence"]),
          ("Reason Not Recorded", s["Reason Not Recorded"]), ("Approval Pending", s["Approval Pending"])])
    report = detect.filter_register(whole_day, employee_id=employee, categories=categories, statuses=status,
                                    clusters=cluster_pick)
    st.caption(f"{len(report)} of {len(whole_day)} rows shown. Cards cover the whole date and departments selected.")
    table(report)
    downloads(report, f"attendance_{day}", {"Category summary": detect.category_summary(report)})

elif page == "Kaggle Data Insights":
    st.caption("No departments, names, full dates, approval status or HR leave types exist in this dataset, "
               "so department filters and the analysis period do not apply here.")
    data, log = kaggle_records()
    kpis([("Raw rows", log["raw_rows"]), ("Clean absence records", log["clean_rows"]),
          ("Duplicates removed", log["exact_duplicates"]), ("Employees", data["ID"].nunique())])
    mapped = data["leave_category"].value_counts().reindex(LEAVE_CATEGORIES, fill_value=0)
    coverage = pd.DataFrame({"leave_category": LEAVE_CATEGORIES, "records": mapped.values})
    coverage["available_in_dataset"] = coverage["records"].map(lambda n: "Yes" if n else "No")
    st.subheader("Which categories the real data supports")
    table(coverage)
    reasons = data["reason_description"].value_counts().head(12).rename_axis("reason").reset_index(name="records")
    chart(viz.simple_bar(reasons, "reason", "records", "Most frequent reason codes", horizontal=True, height=460))
    months = data["Month of absence"].value_counts().sort_index()
    months = pd.DataFrame({"month": [pd.Timestamp(2000, m, 1).strftime("%b") for m in months.index],
                           "records": months.values})
    days = data["Day of the week"].value_counts().sort_index()
    days = pd.DataFrame({"weekday": days.index.map({2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri"}),
                         "records": days.values})
    left, right = st.columns(2)
    with left:
        chart(viz.simple_bar(months, "month", "records", "Records by month (all years)"))
    with right:
        chart(viz.simple_bar(days, "weekday", "records", "Records by weekday"))
    st.caption("Reason codes are sensitive health information. This page shows them only in aggregate.")

elif page == "Data Import":
    st.caption("**Steps:** 1 Upload  \u2192  2 Match columns  \u2192  3 Check codes  \u2192  4 Analyse. "
               "The file is processed in memory only: nothing is saved to disk or sent anywhere, and it is gone "
               "when you close the browser tab.")
    if imported:
        st.success(f"Analysing **{md_escape(imported['filename'])}**: {imported['report'].rows_out:,} daily records, "
                   f"{imported['report'].employees:,} employees. All other pages now show this file.")
        for note in imported["report"].notes:
            st.caption(f"Note: {note}")
        for warning in imported["report"].warnings:
            st.warning(warning)
        if imported["model_error"]:
            st.info(f"Model not trained on this file: {imported['model_error']}")
        else:
            st.caption("A model was trained on this file for the Model Performance page (kept in memory only).")
        st.divider()
    upload = st.file_uploader("HR attendance or leave file", type=["csv", "xlsx", "xls"], key="hr_upload")
    with st.expander("No file yet? Try the synthetic sample files"):
        for name in ["sample_leave_records.csv", "sample_employee_list.csv", "sample_daily_attendance.csv"]:
            if (SAMPLE_DIR / name).exists():
                st.download_button(f"Download {name}", (SAMPLE_DIR / name).read_bytes(), name, "text/csv",
                                   key=f"sample-{name}")
        st.caption("Made-up data with invented column names, only to show the upload flow.")
        st.download_button("Download blank CSV template (standard daily format)",
                           pd.DataFrame(columns=ATTENDANCE_COLUMNS).to_csv(index=False),
                           "attendance_template.csv", key="template")
    if upload is None:
        st.info("Choose a file to begin.")
        st.stop()
    content = upload.getvalue()
    digest = hashlib.sha1(content).hexdigest()[:10]
    try:
        raw = read_upload(content, upload.name)
    except Exception as error:
        st.error(f"The file could not be read: {error}")
        st.stop()
    if raw.empty:
        st.error("The file has no data rows.")
        st.stop()
    st.write(f"Read **{len(raw):,} rows** and **{len(raw.columns)} columns** from {md_escape(upload.name)}.")
    with st.expander("Column names found"):
        st.write(", ".join(raw.columns))

    guessed = importer.guess_mapping(raw.columns)
    layouts = {"daily": "Daily attendance (one row per employee per day)",
               "records": "Leave records (one row per leave application)"}
    guess = importer.guess_layout(guessed)
    layout = st.radio("File layout", list(layouts), format_func=layouts.get, horizontal=True,
                      index=0 if guess in ("daily", "unknown") else 1, key=f"layout-{digest}")
    if layout == "records" and "attendance_status" in guessed and "approval_status" not in guessed:
        guessed["approval_status"] = guessed.pop("attendance_status")
    if layout == "daily" and guess == "records":
        guessed.pop("date", None)
    wanted = {"daily": ["employee_id", "employee_name", "department", "date", "attendance_status",
                        "leave_category", "recorded_reason", "approval_status"],
              "records": ["employee_id", "employee_name", "department", "leave_category", "leave_start_date",
                          "leave_end_date", "leave_duration_days", "recorded_reason", "approval_status"]}[layout]
    st.subheader("1. Match columns")
    st.caption("Fields marked * are required. Choose '(not in file)' for anything your export lacks.")
    mapping, columns = {}, st.columns(3)
    for position, name in enumerate(wanted):
        options = ["(not in file)"] + list(raw.columns)
        default = options.index(guessed[name]) if guessed.get(name) in options else 0
        label = importer.FIELD_LABELS[name] + (" *" if name in importer.REQUIRED[layout] else "")
        choice = columns[position % 3].selectbox(label, options, index=default, key=f"map-{digest}-{layout}-{name}")
        if choice != "(not in file)":
            mapping[name] = choice
    if len(set(mapping.values())) < len(mapping):
        st.warning("The same column is used for more than one field.")
    needed = [importer.FIELD_LABELS[f] for f in importer.REQUIRED[layout] if f not in mapping]
    if needed:
        st.error("Required fields not matched: " + ", ".join(needed))
        st.stop()

    category_map, status_map = {}, {}
    st.subheader("2. Check how codes are interpreted")
    if layout == "daily":
        st.caption("Attendance codes. 'Ignore' leaves the row out (weekly off, holiday, unknown codes).")
        table = importer.value_table(raw[mapping["attendance_status"]], importer.suggest_status)
        edited = st.data_editor(table, hide_index=True, disabled=["raw_value", "rows"], key=f"status-{digest}",
                                column_config={"mapped_to": st.column_config.SelectboxColumn(
                                    "Treat as", options=["Present", "Absent", "Ignore"], required=True)})
        status_map = dict(zip(edited["raw_value"], edited["mapped_to"]))
    if "leave_category" in mapping:
        st.caption("Leave types. Suggestions are guesses from the wording; for example PL is read as Privilege "
                   "(Earned) Leave. Blank values become 'Reason Not Recorded'. Change anything that is wrong.")
        table = importer.value_table(raw[mapping["leave_category"]], importer.suggest_category)
        edited = st.data_editor(table, hide_index=True, disabled=["raw_value", "rows"],
                                key=f"category-{digest}-{mapping['leave_category']}",
                                column_config={"mapped_to": st.column_config.SelectboxColumn(
                                    "Leave category", options=LEAVE_CATEGORIES, required=True)})
        category_map = dict(zip(edited["raw_value"], edited["mapped_to"]))
    else:
        st.caption("No leave-type column, so every absence will be 'Reason Not Recorded'.")

    st.subheader("3. Calendar and options")
    weekly_off, closed_scope, holiday_file, roster_file = (6,), "national", None, None
    if layout == "records":
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        picked = st.multiselect("Weekly off days", days, default=["Sunday"], key=f"off-{digest}")
        weekly_off = tuple(days.index(d) for d in picked)
        closed_scope = st.selectbox("Which holidays are closed days?", list(CLOSED_SCOPES), index=0,
                                    format_func=CLOSED_SCOPES.get, key=f"closed-{digest}")
        holiday_file = st.file_uploader("Your plant's holiday calendar (optional CSV: date, name)", type="csv",
                                        key=f"holidays-{digest}")
        roster_file = st.file_uploader("Employee list (optional, strongly recommended): employee ID, name, "
                                       "department", type=["csv", "xlsx", "xls"], key=f"roster-{digest}")
        st.caption("Leave applications only list people who took leave. Without an employee list, everyone who "
                   "never took leave is missing from the headcount and absence rates will look too high.")
    else:
        holiday_file = st.file_uploader("Your plant's holiday calendar (optional CSV: date, name). Used for the "
                                        "festival-timing model feature.", type="csv", key=f"holidays-{digest}")
    festival_remarks = False
    if "recorded_reason" in mapping:
        festival_remarks = st.checkbox(
            "Festivals are taken as casual/privilege leave: if the HR remarks mention a festival or pooja, "
            "classify the leave as 'Pooja / Festival Vacation'", value=True, key=f"festival-{digest}",
            help="Uses only the wording HR recorded. Sick, emergency, unpaid and unapproved leave are never changed.")
    assume_approved = True
    if "approval_status" not in mapping:
        assume_approved = st.checkbox("No approval column: treat recorded leave types as Approved", value=True,
                                      key=f"assume-{digest}")
    years = sorted({d.year for d in load_holidays()["date"]})
    st.caption(f"Default policy: only national holidays are closed days; festivals are working days and are taken as "
               f"casual or privilege leave. Built-in list covers {years[0]}-{years[-1]} (Central Government, DoPT). "
               "Other years use only the four fixed national days unless you add a calendar.")

    if st.button("Analyse this file", type="primary"):
        try:
            with st.spinner("Preparing the data and training a model on it..."):
                holidays = load_holidays(BytesIO(holiday_file.getvalue())) if holiday_file else load_holidays()
                roster = importer.read_roster(roster_file.getvalue(), roster_file.name) if roster_file else None
                built, report = importer.build_register(
                    raw, mapping, layout, category_map, status_map, holidays, weekly_off, closed_scope,
                    roster, assume_approved, festival_from_remarks=festival_remarks)
                result, model_error = None, None
                try:
                    result = train_model.run_experiment(built, holidays)
                except ValueError as error:
                    model_error = str(error)
            st.session_state["imported"] = {"register": detect.with_cluster(built), "report": report,
                                            "filename": upload.name,
                                            "model": result, "model_error": model_error}
            st.rerun()
        except ValueError as error:
            st.error(str(error))

elif page == "Model Performance":
    st.warning("The model is a pipeline demonstration and is **not suitable for HR decisions**. "
               "Its accuracy is low: weekday, month and duration say little about why someone was away.",
               icon=":material/warning:")

    def show_experiment(result, heading, caption, key):
        table, best, bundle, info = result
        st.subheader(heading)
        st.caption(caption)
        st.write(f"Chronological split at {info['cut_date']}: {info['train_rows']:,} training and "
                 f"{info['test_rows']:,} test leave spells. Saved model: **{bundle['model_name']}** "
                 "(highest macro F1 in cross-validation on the training period).")
        if info["left_out_classes"]:
            st.caption("Not modelled (too few training examples): " + ", ".join(info["left_out_classes"]))
        table_view = table.round(3).rename_axis("model").reset_index()
        st.dataframe(table_view, width="stretch", hide_index=True)
        matrix = info["matrix"].copy()
        matrix.columns = info["classes"]
        chart(viz.confusion_heatmap(matrix))
        with st.expander("Classification report"):
            st.code(info["report"], language=None)
        return bundle

    active_bundle = None
    if imported and imported["model"]:
        active_bundle = show_experiment(
            imported["model"], f"Trained on your uploaded file: {imported['filename']}",
            "Trained and tested in this browser session only; nothing is saved. Scores describe this file, "
            "and a good score does not prove the model is fair or useful.", "uploaded")
    elif imported:
        st.info(f"No model could be trained on your uploaded file: {imported['model_error']}")

    bundle = model_bundle()
    active_bundle = active_bundle or bundle
    reference = st.expander("Reference results: synthetic demo data and real public data",
                            expanded=imported is None)
    with reference:
        st.subheader("Synthetic data: 8 leave types")
        st.caption("Scores reflect patterns programmed into the generator, not real-world accuracy.")
        st.write(f"Saved model: **{bundle['model_name']}** (chosen by cross-validation on the training period).")
        table(pd.read_csv(REPORTS_DIR / "metrics_synthetic.csv").round(3))
        st.subheader("Real data: illness / medical appointment / unjustified")
        table(pd.read_csv(REPORTS_DIR / "metrics_kaggle.csv").round(3))
        left, right = st.columns(2)
        for column, name, caption in [(left, "confusion_synthetic.png", "Confusion matrix, synthetic test set"),
                                      (right, "confusion_kaggle.png", "Confusion matrix, real data")]:
            if (FIGURES_DIR / name).exists():
                column.image(str(FIGURES_DIR / name), caption=caption)
        with st.expander("Full evaluation report (with classification reports)"):
            st.code((REPORTS_DIR / "model_evaluation.txt").read_text(encoding="utf-8"), language=None)

    st.subheader("Try the pipeline on a hypothetical record")
    st.caption("Not linked to any employee and never saved. Model scores are not reliable probabilities.")
    c1, c2, c3, c4, c5 = st.columns(5)
    department = c1.selectbox("Department", active_bundle["departments"], key="scenario_department")
    weekday = c2.selectbox("Start weekday", range(7),
                           format_func=lambda i: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i])
    month = c3.selectbox("Month", range(1, 13), format_func=lambda m: pd.Timestamp(2000, m, 1).strftime("%B"))
    duration = c4.number_input("Duration (working days)", 1, 30, 1)
    gap = c5.number_input("Days to nearest festival (30 = none)", 0, 30, 30)
    scores = predict_scenario(active_bundle, department, weekday, month, duration, festival_gap=int(gap))
    chart(viz.simple_bar(scores, "leave_category", "model_score_pct", "Model scores (%)", horizontal=True))
