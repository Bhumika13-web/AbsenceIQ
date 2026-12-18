"""Train and compare leave-reason classifiers, then save the chosen one.

Two separate experiments:
  1. REAL data      - how well can reason *groups* be predicted?
  2. SYNTHETIC data - the full leave-category pipeline.

Run:  python -m src.train_model
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.calendar_india import festival_gap, load_holidays
from src.config import FIGURES_DIR, MODEL_CATEGORIES, MODEL_PATH, REPORTS_DIR
from src.data_preprocessing import clean_kaggle, load_attendance, load_kaggle

try:                                   # optional dependency
    from xgboost import XGBClassifier
except Exception:                      # not installed, or its native library fails to load
    XGBClassifier = None

SEED = 42
CATEGORICAL = ["department", "weekday", "month"]
NUMERIC = ["duration", "prior_spells_90d", "prior_days_90d", "days_since_last",
           "festival_gap", "festival_known"]
FEATURES = CATEGORICAL + NUMERIC
KAGGLE_CATEGORICAL = ["Month of absence", "Day of the week", "Seasons"]
KAGGLE_NUMERIC = ["Absenteeism time in hours"]


def _derive_spells(register: pd.DataFrame) -> pd.DataFrame:
    """Spells from runs of consecutive absent days, for files without start dates."""
    rows = register.sort_values(["employee_id", "date"]).reset_index(drop=True)
    absent = rows["attendance_status"].eq("Absent")
    new_run = ((rows["employee_id"] != rows["employee_id"].shift())
               | ~absent.shift(fill_value=False)
               | (rows["leave_category"] != rows["leave_category"].shift()))
    rows["_run"] = new_run.cumsum()
    runs = rows[absent].groupby("_run").agg(
        employee_id=("employee_id", "first"), department=("department", "first"),
        leave_category=("leave_category", "first"), leave_start_date=("date", "min"),
        leave_duration_days=("date", "size")).reset_index(drop=True)
    return runs


def build_spells(register: pd.DataFrame, holidays: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per absence spell, with history taken from EARLIER spells only."""
    holidays = holidays if holidays is not None else load_holidays()
    absent = register[register["attendance_status"] == "Absent"]
    known = absent.dropna(subset=["leave_start_date", "leave_duration_days"])
    if len(absent) and len(known) < 0.5 * len(absent):
        spells = _derive_spells(register)
    else:
        spells = (known.sort_values("date").drop_duplicates(["employee_id", "leave_start_date"])
                  .sort_values(["employee_id", "leave_start_date"]).reset_index(drop=True))
    spells = spells.sort_values(["employee_id", "leave_start_date"]).reset_index(drop=True)
    history = []
    for _, group in spells.groupby("employee_id", sort=False):
        starts = group["leave_start_date"].tolist()
        lengths = group["leave_duration_days"].tolist()
        for i, start in enumerate(starts):
            recent = [j for j in range(i) if (start - starts[j]).days <= 90]
            history.append((len(recent), sum(lengths[j] for j in recent),
                            (start - starts[i - 1]).days if i else 999))
    spells[["prior_spells_90d", "prior_days_90d", "days_since_last"]] = history
    spells["weekday"] = spells["leave_start_date"].dt.dayofweek
    spells["month"] = spells["leave_start_date"].dt.month
    spells["duration"] = spells["leave_duration_days"]
    spells[["festival_gap", "festival_known"]] = festival_gap(spells["leave_start_date"], holidays).to_numpy()
    return spells.sort_values(["leave_start_date", "employee_id"]).reset_index(drop=True)


def make_pipeline(estimator, categorical, numeric) -> Pipeline:
    prepare = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numbers", StandardScaler(), numeric),
    ])
    return Pipeline([("prepare", prepare), ("model", estimator)])


def candidates() -> dict:
    models = {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10,
                                                class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                                class_weight="balanced", random_state=SEED),
    }
    if XGBClassifier is not None:
        models["XGBoost (optional)"] = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                                     random_state=SEED)
    return models


def score(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": precision,
            "recall_macro": recall, "f1_macro": f1, "f1_weighted": weighted}


def save_confusion(y_true, y_pred, labels, title, filename):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=labels), display_labels=labels).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=130)
    plt.close(fig)


def run_kaggle_experiment():
    """Cross-validation grouped by employee, so no person is in both train and test."""
    data, _ = clean_kaggle(load_kaggle())
    data = data[data["reason_group"] != "Other / undefined"].reset_index(drop=True)
    X = data[KAGGLE_CATEGORICAL + KAGGLE_NUMERIC]
    encoder = LabelEncoder()
    y = encoder.fit_transform(data["reason_group"])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, data["ID"]))
    results, predictions = {}, {}
    for name, estimator in candidates().items():
        pipeline = make_pipeline(estimator, KAGGLE_CATEGORICAL, KAGGLE_NUMERIC)
        predicted = cross_val_predict(pipeline, X, y, cv=folds)
        results[name] = score(y, predicted)
        predictions[name] = encoder.inverse_transform(predicted)
    table = pd.DataFrame(results).T
    best = table.drop("Baseline (most frequent)")["f1_macro"].idxmax()
    truth = encoder.inverse_transform(y)
    save_confusion(truth, predictions[best], list(encoder.classes_),
                   f"REAL data, {best} (cross-validated)", "confusion_kaggle.png")
    return table, best, classification_report(truth, predictions[best], zero_division=0)


def run_experiment(register: pd.DataFrame, holidays=None, min_spells: int = 150, min_class_train: int = 5):
    """Chronological split: older spells train the model, the newest 20% test it.

    Works on any register in the standard format. Raises ValueError (with a plain
    message) when the data is too small or has fewer than two usable leave types.
    """
    spells = build_spells(register, holidays)
    spells = spells[spells["leave_category"].isin(MODEL_CATEGORIES)].reset_index(drop=True)
    if len(spells) < min_spells:
        raise ValueError(f"Only {len(spells)} labelled leave spells were found; at least {min_spells} are "
                         "needed to train and test a model. The dashboard analysis is unaffected.")
    cut_date = spells["leave_start_date"].iloc[int(len(spells) * 0.8)]
    train = spells[spells["leave_start_date"] < cut_date]
    test = spells[spells["leave_start_date"] >= cut_date]
    counts = train["leave_category"].value_counts()
    classes = [c for c in MODEL_CATEGORIES if counts.get(c, 0) >= min_class_train]
    if len(classes) < 2:
        raise ValueError("Fewer than two leave types have enough training examples, so no classifier "
                         "can be trained on this file.")
    left_out = sorted(set(spells["leave_category"]) - set(classes))
    excluded_test = int((~test["leave_category"].isin(classes)).sum())
    train = train[train["leave_category"].isin(classes)].reset_index(drop=True)
    test = test[test["leave_category"].isin(classes)].reset_index(drop=True)
    if len(test) < 10:
        raise ValueError("Too few spells remain in the test period to evaluate a model.")
    encoder = LabelEncoder().fit(classes)
    y_train = encoder.transform(train["leave_category"])
    y_test = encoder.transform(test["leave_category"])

    # The model is chosen using the training period only.
    cv_scores, fitted, test_scores = {}, {}, {}
    for name, estimator in candidates().items():
        pipeline = make_pipeline(estimator, CATEGORICAL, NUMERIC)
        fold_scores = []
        for fit_index, check_index in TimeSeriesSplit(4).split(train):
            try:
                model = clone(pipeline)
                model.fit(train[FEATURES].iloc[fit_index], y_train[fit_index])
                predicted = model.predict(train[FEATURES].iloc[check_index])
                fold_scores.append(score(y_train[check_index], predicted)["f1_macro"])
            except Exception:          # e.g. a fold that does not contain every class
                continue
        cv_scores[name] = float(np.mean(fold_scores)) if fold_scores else float("nan")
        fitted[name] = pipeline.fit(train[FEATURES], y_train)
        test_scores[name] = score(y_test, fitted[name].predict(test[FEATURES]))

    table = pd.DataFrame(test_scores).T
    table.insert(0, "cv_f1_macro_train", pd.Series(cv_scores))
    # XGBoost is reported but not saved, so the app does not depend on an optional package.
    portable = [n for n in cv_scores if not n.startswith(("Baseline", "XGBoost"))]
    best = max(portable, key=lambda n: -1 if np.isnan(cv_scores[n]) else cv_scores[n])
    predicted = encoder.inverse_transform(fitted[best].predict(test[FEATURES]))
    truth = test["leave_category"].to_numpy()
    bundle = {
        "pipeline": fitted[best], "classes": list(encoder.classes_), "features": FEATURES,
        "model_name": best, "sklearn_version": sklearn.__version__,
        "departments": sorted(spells["department"].unique()),
    }
    info = {"train_rows": len(train), "test_rows": len(test), "cut_date": f"{cut_date:%Y-%m-%d}",
            "classes": classes, "left_out_classes": left_out, "excluded_test_rows": excluded_test,
            "truth": truth, "predicted": predicted,
            "report": classification_report(truth, predicted, labels=classes, zero_division=0),
            "matrix": pd.DataFrame(confusion_matrix(truth, predicted, labels=classes),
                                   index=classes, columns=range(1, len(classes) + 1))}
    return table, best, bundle, info


def run_synthetic_experiment():
    table, best, bundle, info = run_experiment(load_attendance())
    bundle["trained_on"] = "SYNTHETIC DEMO data only"
    save_confusion(info["truth"], info["predicted"], info["classes"],
                   f"SYNTHETIC test data, {best}", "confusion_synthetic.png")
    return table, best, bundle, info


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    real_table, real_best, real_report = run_kaggle_experiment()
    table, best, bundle, info = run_synthetic_experiment()
    joblib.dump(bundle, MODEL_PATH)
    table.to_csv(REPORTS_DIR / "metrics_synthetic.csv", index_label="model")
    real_table.to_csv(REPORTS_DIR / "metrics_kaggle.csv", index_label="model")

    baseline = real_table.loc["Baseline (most frequent)"]
    lines = [
        "MODEL EVALUATION  (all numbers produced by src/train_model.py)",
        "=" * 72,
        "",
        "EXPERIMENT 1 - REAL PUBLIC DATA",
        "Target: illness (ICD) / medical appointment / unjustified absence.",
        "Features: month, weekday, season, hours. Employee ID only groups the folds.",
        "Personal attributes (age, BMI, smoking, drinking, children...) are deliberately unused.",
        "5-fold cross-validation, grouped by employee.",
        "",
        real_table.round(3).to_string(),
        "",
        f"Best by macro F1: {real_best} (baseline accuracy {baseline['accuracy']:.3f}, "
        f"baseline macro F1 {baseline['f1_macro']:.3f})",
        "",
        real_report,
        "",
        "EXPERIMENT 2 - SYNTHETIC DEMO DATA",
        "These scores only show that the pipeline recovers patterns written into the",
        "data generator. They say NOTHING about accuracy on Tata Motors or any real company.",
        f"Target: {len(MODEL_CATEGORIES)} leave types (Unapproved / Not Recorded are record statuses, excluded).",
        f"Features: {', '.join(FEATURES)}",
        "festival_gap = days to the nearest festival holiday in the official DoPT list (data/india_holidays.csv).",
        "In the synthetic data, festival leave is ASSUMED to cluster around those dates, so this feature helps",
        "only because the generator was written that way.",
        "Excluded to avoid leakage: employee ID, recorded reason, approval status, attendance status.",
        f"Chronological split at {info['cut_date']}: {info['train_rows']} train, {info['test_rows']} test spells.",
        "cv_f1_macro_train = time-ordered cross-validation inside the training period.",
        "",
        table.round(3).to_string(),
        "",
        f"SAVED MODEL: {best}",
        "Why: highest macro F1 in training-period cross-validation among the scikit-learn",
        "models. Macro F1 treats rare categories as equally important as common ones.",
        "XGBoost is compared but never saved, to keep it an optional dependency.",
        "",
        info["report"],
        "",
        "Confusion matrix (rows = actual, columns = predicted, numbered in row order):",
        info["matrix"].to_string(),
    ]
    (REPORTS_DIR / "model_evaluation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
