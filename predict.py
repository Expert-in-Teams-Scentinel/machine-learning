#!/usr/bin/env python3
import json
import sys
import joblib
from pathlib import Path


def align_one(sample_dict, feature_names):
    return [sample_dict.get(k, 0) for k in feature_names]


def main():
    if len(sys.argv) < 3:
        print("Usage: python predict.py model.pkl new_readings.json")
        sys.exit(1)

    model_path = Path(sys.argv[1])
    data_path = Path(sys.argv[2])

    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_names = artifact["feature_names"]

    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    X = []
    rows = []
    for row in data:
        metrics = row.get("metrics", {})
        # we ignore metrics["action"] here on purpose
        metrics.pop("action", None)
        X.append(align_one(metrics, feature_names))
        rows.append(row)

    preds = model.predict(X)

    # print a simple pairing
    for row, pred in zip(rows, preds):
        rid = row.get("id")
        print(f"id={rid}: predicted_action={pred}")


if __name__ == "__main__":
    main()
