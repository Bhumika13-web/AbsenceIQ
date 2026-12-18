"""Forecast how many employees will be absent on the next working days.

Works on daily TOTALS only (no individual is modelled). The result is a planning aid:
every forecast is compared with two simple baselines on a held-out final stretch of the
data, and the winner of a time-ordered validation is used.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.calendar_india import festival_gap, load_holidays, working_days

LAG = 14                      # the model only uses information that is at least 14 working days old
MIN_DAYS = 120
BASE_WEEKDAY = "Baseline: same weekday, recent weeks"
BASE_LEVEL = "Baseline: recent 28-day average"
CAT = ["weekday", "month"]
NUM = ["festival_gap", "festival_known", "after_gap", "before_gap", "level"]


def daily_series(register: pd.DataFrame) -> pd.DataFrame:
    absent = register["attendance_status"].eq("Absent")
    grouped = absent.groupby(register["date"])
    series = pd.DataFrame({"headcount": grouped.size(), "absent": grouped.sum().astype(int)}).sort_index()
    series["rate"] = series["absent"] / series["headcount"]
    return series


def _features(history: pd.DataFrame, future_days: pd.DatetimeIndex, holidays: pd.DataFrame) -> pd.DataFrame:
    days = history.index.append(future_days)
    frame = pd.DataFrame(index=days)
    frame["weekday"] = days.dayofweek
    frame["month"] = days.month
    gaps = pd.Series(days).diff().dt.days.fillna(1).to_numpy()
    frame["after_gap"] = gaps                               # days since the previous working day
    frame["before_gap"] = np.append(gaps[1:], 1)            # days until the next working day
    fest = festival_gap(days, holidays)
    frame["festival_gap"], frame["festival_known"] = fest["festival_gap"].to_numpy(), fest["festival_known"].to_numpy()
    rate = history["rate"]
    n = len(history)
    level = rate.rolling(28).mean().shift(LAG)
    same_weekday = rate.groupby(rate.index.dayofweek).transform(lambda s: s.rolling(4).mean().shift(2))
    frame["level"] = np.append(level.to_numpy(), np.full(len(future_days), rate.tail(28).mean()))
    recent = {w: rate[rate.index.dayofweek == w].tail(4).mean() for w in range(7)}
    frame[BASE_WEEKDAY] = np.append(same_weekday.to_numpy(), [recent.get(d, np.nan) for d in future_days.dayofweek])
    frame[BASE_LEVEL] = frame["level"]
    frame["rate"] = np.append(rate.to_numpy(), np.full(len(future_days), np.nan))
    return frame


def _models():
    prepare = lambda: ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT),
                                         ("n", StandardScaler(), NUM)])
    return {"Ridge regression": Pipeline([("p", prepare()), ("m", Ridge(alpha=5.0))]),
            "Random Forest": Pipeline([("p", prepare()), ("m", RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=1))])}


def infer_weekly_off(register: pd.DataFrame) -> tuple:
    worked = set(register["date"].dt.dayofweek.unique())
    return tuple(d for d in range(7) if d not in worked)


def run_forecast(register: pd.DataFrame, horizon: int = 10, holidays=None, closed_scope: str = "national") -> dict:
    """Return history, forecast table, backtest scores. Raises ValueError if data is too short."""
    holidays = holidays if holidays is not None else load_holidays()
    history = daily_series(register)
    if len(history) < MIN_DAYS:
        raise ValueError(f"Only {len(history)} working days of data were found; at least {MIN_DAYS} are needed "
                         "to forecast reliably.")
    weekly_off = infer_weekly_off(register)
    last = history.index.max()
    future = working_days(last + pd.Timedelta(days=1), last + pd.Timedelta(days=60), holidays,
                          weekly_off, closed_scope)[:horizon]
    frame = _features(history, future, holidays)
    known = frame.iloc[:len(history)].dropna(subset=["level", BASE_WEEKDAY, "rate"])
    split = int(len(known) * 0.8)
    train, test = known.iloc[:split], known.iloc[split:]
    headcount_test = history.loc[test.index, "headcount"].to_numpy()
    actual_test = history.loc[test.index, "absent"].to_numpy()

    def people_error(rate_prediction, index):
        hc = history.loc[index, "headcount"].to_numpy()
        return np.abs(np.asarray(rate_prediction) * hc - history.loc[index, "absent"].to_numpy())

    # Choose by validation inside the training period only.
    validation, fitted = {}, {}
    for name, model in _models().items():
        errors = []
        for fit_i, check_i in TimeSeriesSplit(4).split(train):
            fold = _models()[name]
            fold.fit(train.iloc[fit_i][CAT + NUM], train.iloc[fit_i]["rate"])
            errors.append(people_error(fold.predict(train.iloc[check_i][CAT + NUM]), train.index[check_i]).mean())
        validation[name] = float(np.mean(errors))
        fitted[name] = model.fit(train[CAT + NUM], train["rate"])
    for name in (BASE_WEEKDAY, BASE_LEVEL):
        validation[name] = float(people_error(train[name].to_numpy(), train.index).mean())
    best = min(validation, key=validation.get)

    rows, predictions = [], {}
    for name in validation:
        predicted = fitted[name].predict(test[CAT + NUM]) if name in fitted else test[name].to_numpy()
        predictions[name] = predicted
        error = people_error(predicted, test.index)
        rows.append({"model": name, "validation_MAE_people": round(validation[name], 2),
                     "test_MAE_people": round(float(error.mean()), 2),
                     "test_WAPE_pct": round(100 * float(error.sum() / max(actual_test.sum(), 1)), 1),
                     "chosen": "yes" if name == best else ""})
    scores = pd.DataFrame(rows)

    # Approximate 80% band from the chosen model's errors on the held-out period.
    residual = (test["rate"].to_numpy() - predictions[best])
    q_low, q_high = np.quantile(residual, [0.1, 0.9])
    if best in fitted:
        final = _models()[best]
        full = known
        final.fit(full[CAT + NUM], full["rate"])
        rate_forecast = final.predict(frame.iloc[len(history):][CAT + NUM])
    else:
        rate_forecast = frame.iloc[len(history):][best].to_numpy()
    headcount = int(history["headcount"].iloc[-1])
    forecast = pd.DataFrame({
        "date": future, "weekday": future.day_name(),
        "expected_absent": np.round(np.clip(rate_forecast, 0, 1) * headcount, 1),
        "low": np.round(np.clip(rate_forecast + q_low, 0, 1) * headcount, 1),
        "high": np.round(np.clip(rate_forecast + q_high, 0, 1) * headcount, 1),
        "expected_rate_pct": np.round(100 * np.clip(rate_forecast, 0, 1), 2)})
    return {"history": history, "forecast": forecast, "scores": scores, "best": best, "headcount": headcount,
            "weekly_off": weekly_off, "test_days": len(test),
            "beats_baseline": bool(scores.loc[scores["chosen"] == "yes", "test_MAE_people"].iloc[0]
                                   <= scores[scores["model"].str.startswith("Baseline")]["test_MAE_people"].min())}
