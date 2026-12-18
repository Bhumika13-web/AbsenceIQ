"""Load the saved model and score a HYPOTHETICAL leave record.

The result is never written into attendance data and is never linked to an
employee. Recorded HR information is the only source of a person's leave reason.
"""
import joblib
import pandas as pd
import sklearn

from src.config import MODEL_PATH


def load_model(path=MODEL_PATH) -> dict:
    """Load the model; retrain if it is missing or from another scikit-learn version."""
    try:
        bundle = joblib.load(path)     # only ever load model files you created yourself
        if bundle["sklearn_version"] == sklearn.__version__:
            return bundle
    except Exception:
        pass
    from src import train_model
    train_model.main()
    return joblib.load(MODEL_PATH)


def predict_scenario(bundle: dict, department: str, weekday: int, month: int, duration: int,
                     prior_spells_90d: int = 0, prior_days_90d: int = 0,
                     days_since_last: int = 999, festival_gap: int = 30,
                     festival_known: int = 1) -> pd.DataFrame:
    record = pd.DataFrame([{
        "department": department, "weekday": weekday, "month": month, "duration": duration,
        "prior_spells_90d": prior_spells_90d, "prior_days_90d": prior_days_90d,
        "days_since_last": days_since_last,
        "festival_gap": festival_gap, "festival_known": festival_known,
    }])[bundle["features"]]
    probabilities = bundle["pipeline"].predict_proba(record)[0]
    labels = [bundle["classes"][i] for i in bundle["pipeline"].classes_]
    return (pd.DataFrame({"leave_category": labels, "model_score_pct": (100 * probabilities).round(1)})
            .sort_values("model_score_pct", ascending=False).reset_index(drop=True))
