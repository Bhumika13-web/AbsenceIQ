"""Plotly charts used by the dashboard."""
import pandas as pd
import plotly.express as px

from src.config import LEAVE_CATEGORIES

NAVY, BLUE, GREY = "#0b2e59", "#2a78d6", "#9aa3af"
# Chart colours per display mode. The app calls set_mode() on every run, so charts follow light/dark.
_MODES = {
    "light": dict(ink="#1f2937", title="#0b2e59", grid="#e5e7eb", axis="#d1d5db", main=NAVY, accent=BLUE,
                  ring="#ffffff", hover="#ffffff", band="rgba(42,120,214,0.18)",
                  scale=[[0, "#eef4fc"], [0.5, "#6fa8f0"], [1, NAVY]]),
    "dark": dict(ink="#e3e8f0", title="#e3e8f0", grid="#2a3548", axis="#3a475c", main="#6fa8f0", accent="#b3d2f7",
                 ring="#121a28", hover="#1b2638", band="rgba(111,168,240,0.22)",
                 scale=[[0, "#16233a"], [0.5, "#2a78d6"], [1, "#b3d2f7"]]),
}
T = dict(_MODES["light"])


def set_mode(mode: str):
    T.clear()
    T.update(_MODES.get(mode, _MODES["light"]))
# Fixed colour per category, so a filter never repaints the others.
COLORS = dict(zip(LEAVE_CATEGORIES, ["#eb6834", "#2a78d6", "#1baf7a", "#4a3aa7",
                                     "#e34948", "#eda100", "#e87ba4", "#008300",
                                     "#7f1d1d", GREY]))


def _style(figure, title, height=400):
    figure.update_layout(
        title=dict(text=title, font=dict(color=T["title"], size=15), x=0, xanchor="left"), height=height,
        margin=dict(l=10, r=10, t=55, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="",
        font=dict(family="Source Sans Pro, Segoe UI, Arial, sans-serif", size=13, color=T["ink"]),
        hoverlabel=dict(bgcolor=T["hover"], font_size=13), colorway=[T["main"], T["accent"], GREY])
    figure.update_xaxes(showline=True, linecolor=T["axis"], ticks="outside", tickcolor=T["axis"], gridcolor=T["grid"])
    return figure


def reason_pie(summary: pd.DataFrame):
    data = summary[summary["absence_days"] > 0]
    figure = px.pie(data, names="leave_category", values="absence_days", color="leave_category",
                    color_discrete_map=COLORS)
    figure.update_traces(textinfo="percent", textposition="inside",
                         marker=dict(line=dict(color=T["ring"], width=2)))
    return _style(figure, "Leave reason distribution (share of absence days)", 430)


def department_bar(availability: pd.DataFrame):
    figure = px.bar(availability, x="department", y="absence_rate_pct",
                    labels={"department": "", "absence_rate_pct": "Absence rate (%)"},
                    hover_data=["absent_days", "scheduled_days"], color_discrete_sequence=[T["main"]])
    figure.update_yaxes(gridcolor=T["grid"], rangemode="tozero")
    return _style(figure, "Department-wise absenteeism rate")


def monthly_line(trend: pd.DataFrame):
    figure = px.line(trend, x="month", y="absence_rate_pct", markers=True,
                     labels={"month": "", "absence_rate_pct": "Absence rate (%)"},
                     hover_data=["absent_days"], color_discrete_sequence=[T["accent"]])
    figure.update_xaxes(tickformat="%b %Y")
    figure.update_yaxes(gridcolor=T["grid"], rangemode="tozero")
    return _style(figure, "Monthly absenteeism trend")


def monthly_category_bar(table: pd.DataFrame):
    long = table.reset_index().melt(id_vars="month", var_name="leave_category", value_name="days")
    figure = px.bar(long, x="month", y="days", color="leave_category", color_discrete_map=COLORS,
                    labels={"month": "", "days": "Absence days"})
    figure.update_xaxes(type="category")
    return _style(figure, "Monthly leave trends by category", 460)


def weekday_heatmap(table: pd.DataFrame):
    figure = px.imshow(table, text_auto=".1f", aspect="auto", color_continuous_scale=T["scale"],
                       labels=dict(x="", y="", color="Absence %"))
    return _style(figure, "Weekday-wise absence rate (%) by department", 430)


def department_comparison(table: pd.DataFrame):
    long = table.reset_index().melt(id_vars="department", var_name="leave_category", value_name="days")
    figure = px.bar(long, y="department", x="days", color="leave_category", orientation="h",
                    color_discrete_map=COLORS, labels={"department": "", "days": "Absence days"})
    return _style(figure, "Department-wise leave comparison", 460)


def simple_bar(data: pd.DataFrame, x: str, y: str, title: str, horizontal=False, height=400):
    figure = px.bar(data, x=y if horizontal else x, y=x if horizontal else y,
                    orientation="h" if horizontal else "v", color_discrete_sequence=[T["main"]],
                    labels={x: "", y: y.replace("_", " ").title()})
    if horizontal:
        figure.update_yaxes(autorange="reversed")
    return _style(figure, title, height)


def confusion_heatmap(matrix: pd.DataFrame):
    """Rows = actual category, columns = predicted category."""
    figure = px.imshow(matrix, text_auto=True, aspect="auto", color_continuous_scale=T["scale"],
                       labels=dict(x="Predicted", y="Actual", color="Spells"))
    figure.update_xaxes(tickangle=-35)
    return _style(figure, "Confusion matrix on the test period", 520)


def usage_histogram(table: pd.DataFrame, column: str, title: str):
    figure = px.histogram(table, x=column, color_discrete_sequence=[T["main"]],
                          labels={column: "Days used", "count": "Employees"})
    figure.update_traces(xbins=dict(size=1))
    figure.update_yaxes(gridcolor=T["grid"], title="Employees")
    return _style(figure, title, 360)


def forecast_chart(history: pd.DataFrame, forecast: pd.DataFrame, headcount: int, days_shown: int = 60):
    import plotly.graph_objects as go
    recent = history.tail(days_shown)
    figure = go.Figure()
    figure.add_scatter(x=recent.index, y=recent["absent"], mode="lines", name="Actual absent",
                       line=dict(color=T["main"], width=2))
    figure.add_scatter(x=forecast["date"], y=forecast["high"], mode="lines", line=dict(width=0),
                       showlegend=False, hoverinfo="skip")
    figure.add_scatter(x=forecast["date"], y=forecast["low"], mode="lines", line=dict(width=0), fill="tonexty",
                       fillcolor=T["band"], name="Likely range (about 80%)", hoverinfo="skip")
    figure.add_scatter(x=forecast["date"], y=forecast["expected_absent"], mode="lines+markers",
                       name="Forecast", line=dict(color=T["accent"], width=2, dash="dash"), marker=dict(size=7))
    figure.update_yaxes(gridcolor=T["grid"], rangemode="tozero", title="Employees absent")
    return _style(figure, f"Absent employees: last {len(recent)} working days and forecast", 420)


CLUSTER_COLORS = {"Present": "#2a78d6", "Absent: approved": "#1baf7a", "Absent: not approved": "#e34948",
                  "Absent: approval pending": "#eda100"}


def cluster_columns(table: pd.DataFrame, title: str, percent: bool = False, unit: str = "Employees"):
    """Clustered column chart: one group of columns per department, one column per attendance cluster.

    `table` has one row per department and one column per cluster (counts). With percent=True each group shows
    its share of that department's rows, so a big department does not dwarf a small one.
    """
    data = table.copy()
    if percent:
        data = 100 * data.div(data.sum(axis=1).replace(0, 1), axis=0)
    long = data.reset_index().melt(id_vars=data.index.name or "department", var_name="cluster", value_name="value")
    x = long.columns[0]
    figure = px.bar(long, x=x, y="value", color="cluster", barmode="group", color_discrete_map=CLUSTER_COLORS,
                    category_orders={"cluster": list(CLUSTER_COLORS)}, text="value",
                    labels={x: "", "value": "Share of employees (%)" if percent else unit, "cluster": ""})
    figure.update_traces(texttemplate="%{y:.1f}%" if percent else "%{y:,}", textposition="outside", cliponaxis=False)
    figure.update_yaxes(gridcolor=T["grid"], rangemode="tozero")
    figure = _style(figure, title, 470)
    figure.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, x=0), margin=dict(l=10, r=10, t=55, b=70))
    return figure
