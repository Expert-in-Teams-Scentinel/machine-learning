#!/usr/bin/env python3
"""
Inference for Scentinel ML system.

Supported modes:
- stage1: event detection only
- stage2: event classification only (event assumed)
- auto:   stage1 -> stage2 pipeline
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np


# ============================================================
# Utilities
# ============================================================

def load_model(path: str):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def align_features(metrics: dict, feature_names: list):
    return np.array([[metrics.get(f, 0) for f in feature_names]])


def weighted_vote(predictions, weights):
    scores = defaultdict(float)
    for model_name, label in predictions.items():
        scores[label] += weights.get(model_name, 0.0)
    return max(scores.items(), key=lambda x: x[1])[0], scores


# ============================================================
# Stage 1 inference
# ============================================================

def predict_stage1(model_artifact, metrics):
    X = align_features(metrics, model_artifact["feature_names"])

    preds = {}
    for name, model in model_artifact["models"].items():
        preds[name] = model.predict(X)[0]

    decision, scores = weighted_vote(preds, model_artifact["weights"])

    return {
        "prediction": decision,
        "scores": scores,
        "model_predictions": preds,
    }


# ============================================================
# Stage 2 inference
# ============================================================

def predict_stage2(model_artifact, metrics):
    X = align_features(metrics, model_artifact["feature_names"])

    preds = {}
    for name, model in model_artifact["models"].items():
        preds[name] = model.predict(X)[0]

    decision, scores = weighted_vote(preds, model_artifact["weights"])

    return {
        "prediction": decision,
        "scores": scores,
        "model_predictions": preds,
    }


# ============================================================
# Auto (two-stage) inference
# ============================================================

def predict_auto(bundle, metrics):
    stage1_result = predict_stage1(bundle["stage1"], metrics)

    if stage1_result["prediction"] == "no_action":
        return {
            "prediction": "no_action",
            "stage": 1,
            "stage1": stage1_result,
        }

    stage2_result = predict_stage2(bundle["stage2"], metrics)

    return {
        "prediction": stage2_result["prediction"],
        "stage": 2,
        "stage1": stage1_result,
        "stage2": stage2_result,
    }


# ============================================================
# CLI entrypoint
# ============================================================

def main():
    if len(sys.argv) != 4:
        print(
            "Usage:\n"
            "  predict.py <model.pkl> <reading.json> <mode>\n\n"
            "mode: stage1 | stage2 | auto"
        )
        sys.exit(1)

    model_path = sys.argv[1]
    reading_path = sys.argv[2]
    mode = sys.argv[3]

    with open(reading_path, "r", encoding="utf-8") as f:
        reading = json.load(f)

    metrics = reading.get("metrics", {})
    if not metrics:
        print("No metrics found in input.")
        sys.exit(1)

    model = load_model(model_path)

    if mode == "stage1":
        result = predict_stage1(model, metrics)
    elif mode == "stage2":
        result = predict_stage2(model, metrics)
    elif mode == "auto":
        result = predict_auto(model, metrics)
    else:
        raise ValueError("Invalid mode. Use: stage1 | stage2 | auto")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
