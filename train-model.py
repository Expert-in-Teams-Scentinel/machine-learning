#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
import joblib
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def load_data(json_path: str):
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Could not find {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    X, y = [], []

    for row in data:
        metrics = row.get("metrics", {})
        label = metrics.pop("action", None)
        if label is None:
            continue
        X.append(metrics)
        y.append(label)

    return X, y


def align_features(list_of_dicts):
    feature_names = sorted({k for d in list_of_dicts for k in d.keys()})
    matrix = []
    for d in list_of_dicts:
        matrix.append([d.get(k, 0) for k in feature_names])
    return matrix, feature_names


def can_stratify(labels):
    from collections import Counter
    counts = Counter(labels)
    return all(c >= 2 for c in counts.values())


def main():
    json_path = os.environ.get("READINGS_PATH", "readings.json")
    X_raw, y = load_data(json_path)

    if not X_raw:
        print("No training data found (no metrics/action). Exiting.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(X_raw)} samples from {json_path}")
    print("Label distribution:", Counter(y))

    # --- print a few mock samples for inspection ---
    print("Example data (first 2 samples):")
    for i, (metrics, label) in enumerate(zip(X_raw, y)):
        print(f"Sample {i+1} → action='{label}' | metrics={json.dumps(metrics, indent=2)}")
        if i == 1:
            break
    print("---------------------------------------------\n")

    X, feature_names = align_features(X_raw)

    if can_stratify(y):
        print("Using train/test split with stratify.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        print("Not enough samples per class to stratify or split.")
        X_train, y_train = X, y
        X_test, y_test = None, None

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    clf.fit(X_train, y_train)

    if X_test is not None:
        y_pred = clf.predict(X_test)
        print("=== classification report ===")
        print(classification_report(y_test, y_pred))
    else:
        print("Skipped evaluation (training on full dataset).")

    model_artifact = {
        "model": clf,
        "feature_names": feature_names,
        "label_counts": dict(Counter(y)),
    }

    output_path = os.environ.get("MODEL_PATH", "model.pkl")
    joblib.dump(model_artifact, output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    main()
