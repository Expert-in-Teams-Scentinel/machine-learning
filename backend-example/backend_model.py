
from pathlib import Path
from predict import load_bundle, predict_all_for_metrics

# load once at startup
MODELS, FEATURE_NAMES, ORDER = load_bundle("models/models_bundle.pkl")

def predict_from_metrics(metrics: dict):
    preds, majority = predict_all_for_metrics(MODELS, FEATURE_NAMES, ORDER, metrics)
    return {
        "per_model": preds,
        "majority_vote": majority,
    }
