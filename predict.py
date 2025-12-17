#!/usr/bin/env python3
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple


import joblib


def load_bundle(bundle_path: str = "models/models_bundle.pkl"):
    """
    Load the bundled models artifact produced by train_model.py.
    Returns (models_dict, feature_names, default_order, weights).
    """
    bundle_path = Path(bundle_path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Could not find models bundle at {bundle_path}")

    bundle = joblib.load(bundle_path)
    models = bundle["models"]
    feature_names = bundle["feature_names"]
    default_order = bundle.get("default_order", list(models.keys()))
    weights = bundle.get("weights", None)

    # fallback to equal weights if not present
    if weights is None:
        print("No weights found in bundle, using equal weights.")
        n = len(default_order)
        weights = {name: 1.0 / n for name in default_order}

    return models, feature_names, default_order, weights


def metrics_to_vector(metrics: Dict[str, Any], feature_names: List[str]) -> List[List[float]]:
    """
    Turn a metrics dict into a 2D list [[...]] suitable for sklearn .predict().
    Missing features are filled with 0.
    """
    return [[metrics.get(name, 0) for name in feature_names]]


def predict_all_for_metrics(
    models: Dict[str, Any],
    feature_names: List[str],
    order: List[str],
    weights: Dict[str, float],
    metrics: Dict[str, Any],
) -> Tuple[Dict[str, Any], Any, Dict[Any, float]]:
    """
    Run all models on a single metrics dict.
    Returns (per_model_predictions, weighted_majority_label, vote_scores_per_label).
    """
    # we ignore any 'action' field in metrics if present
    metrics = dict(metrics)  # copy
    metrics.pop("action", None)

    X = metrics_to_vector(metrics, feature_names)

    # individual predictions
    preds: Dict[str, Any] = {}
    for name, model in models.items():
        preds[name] = model.predict(X)[0]

    # weighted voting
    vote_scores: Dict[Any, float] = {}
    for name in order: 
        label = preds[name]
        w = weights.get(name, 0.0)
        vote_scores[label] = vote_scores.get(label, 0.0) + w

    # pick label with highest total weight; tie-break by order
    def sort_key(item):
        label, score = item
        # for tie-breaking: earliest model in 'order' that predicted this label
        first_index = min(
            (i for i, mname in enumerate(order) if preds[mname] == label),
            default=len(order),
        )
        return (-score, first_index)

    majority_label = sorted(vote_scores.items(), key=sort_key)[0][0]

    return preds, majority_label, vote_scores


def cli_main():
    """
    CLI usage:
        python predict_all.py models/models_bundle.pkl new_readings.json

    new_readings.json should be a list of objects like your readings.json:
      [
        {
          "id": 1,
          "sensor_id": 1,
          "ts": "...",
          "metrics": {
            "accel_x": ...,
            "accel_y": ...,
            ...,
            "action": "no_action"   # optional / ignored here
          }
        },
        ...
      ]
    """
    if len(sys.argv) < 3:
        print("Usage: python predict_all.py <models_bundle.pkl> <new_readings.json>")
        sys.exit(1)

    bundle_path = sys.argv[1]
    data_path = sys.argv[2]

    models, feature_names, order, weights = load_bundle(bundle_path)

    data_path = Path(data_path)
    if not data_path.exists():
        print(f"Could not find data file at {data_path}", file=sys.stderr)
        sys.exit(1)

    with data_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    for row in rows:
        metrics = (row.get("metrics") or {})
        preds, majority, vote_scores = predict_all_for_metrics(
            models=models,
            feature_names=feature_names,
            order=order,
            weights=weights,
            metrics=metrics,
        )

        rid = row.get("id")
        print(
            f"id={rid} "
            f"preds={preds} "
            f"vote_scores={vote_scores} "
            f"weighted_majority={majority}"
        )


if __name__ == "__main__":
    cli_main()
