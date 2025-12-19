#!/usr/bin/env python3
"""
Two-stage Machine Learning training pipeline for Scentinel.

Stage 1: Event detection (event vs no_action)
Stage 2: Event type classification (pee, poop, etc.)

Key features:
- Sensor-aware temporal label expansion
- Controlled no_action downsampling via ratio
- Weighted ensemble of 3 models per stage
- Deterministic, auditable, CI/CD-friendly
- Structured model_report.json
"""

import json
import os
import sys
import random
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report


# ============================================================
# Timestamp extraction
# ============================================================

def extract_timestamp(reading):
    """
    Extract timestamp from known fields.
    Supports ISO-8601 strings and UNIX timestamps.
    """
    for key in ("timestamp", "created_at", "time", "ts"):
        if key in reading:
            ts = reading[key]
            break
    else:
        raise KeyError("No timestamp field found in reading")

    if isinstance(ts, (int, float)):
        return datetime.utcfromtimestamp(ts)

    return datetime.fromisoformat(ts.replace("Z", ""))


# ============================================================
# Data loading
# ============================================================

def load_data(path: str):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# Temporal label expansion (sensor-aware)
# ============================================================

def expand_action_labels(readings, pre_minutes=2, post_minutes=20):
    """
    Expand action labels per sensor.

    For each sensor_id independently:
      - Sort readings by timestamp
      - For each action event at time T
      - Label readings in [T - pre, T + post] as that action
    """

    print(
        f"\nApplying temporal label expansion "
        f"({pre_minutes} min before, {post_minutes} min after, per sensor)"
    )

    by_sensor = defaultdict(list)
    for r in readings:
        sensor_id = r.get("sensor_id", "unknown")
        by_sensor[sensor_id].append(r)

    expanded = []

    for sensor_id, sensor_readings in by_sensor.items():
        sensor_readings = sorted(
            sensor_readings,
            key=lambda r: extract_timestamp(r)
        )

        events = []
        for r in sensor_readings:
            action = r.get("metrics", {}).get("action")
            if action and action != "no_action":
                events.append((extract_timestamp(r), action))

        for r in sensor_readings:
            ts = extract_timestamp(r)
            metrics = dict(r.get("metrics", {}))
            original = metrics.get("action", "no_action")

            assigned = original
            for event_time, event_label in events:
                if (
                    event_time - timedelta(minutes=pre_minutes)
                    <= ts
                    <= event_time + timedelta(minutes=post_minutes)
                ):
                    assigned = event_label
                    break

            metrics["action"] = assigned
            expanded.append(metrics)

    print("Label distribution after temporal expansion:")
    print(Counter(m["action"] for m in expanded))

    return expanded


# ============================================================
# Feature alignment
# ============================================================

def align_features(rows):
    feature_names = sorted(
        {k for r in rows for k in r.keys() if k != "action"}
    )
    X = [[r.get(f, 0) for f in feature_names] for r in rows]
    y = [r["action"] for r in rows]
    return X, y, feature_names


# ============================================================
# Controlled downsampling
# ============================================================

def downsample_no_action(X, y, ratio, seed=42):
    """
    Keep all event samples.
    Keep at most ratio * (#events) no_action samples.
    """
    random.seed(seed)

    event_idx = [i for i, lbl in enumerate(y) if lbl != "no_action"]
    no_action_idx = [i for i, lbl in enumerate(y) if lbl == "no_action"]

    if not event_idx:
        return X, y

    max_no_action = ratio * len(event_idx)

    if len(no_action_idx) > max_no_action:
        no_action_idx = random.sample(no_action_idx, max_no_action)

    selected = event_idx + no_action_idx
    random.shuffle(selected)

    return [X[i] for i in selected], [y[i] for i in selected]


# ============================================================
# Model definitions
# ============================================================

def make_models():
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=42
        ),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                multi_class="multinomial",
                solver="lbfgs",
                random_state=42,
            ),
        ),
    }


def train_and_score(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    acc = accuracy_score(yte, pred)
    f1 = f1_score(yte, pred, average="macro", zero_division=0)
    score = 0.5 * acc + 0.5 * f1

    return model, {
        "accuracy": acc,
        "macro_f1": f1,
        "score": score,
    }


def compute_weights(metrics):
    total = sum(max(m["score"], 1e-6) for m in metrics.values())
    return {k: max(v["score"], 1e-6) / total for k, v in metrics.items()}


# ============================================================
# Main pipeline
# ============================================================

def main():
    readings_path = os.environ.get("READINGS_PATH", "readings.json")
    model_dir = Path(os.environ.get("MODEL_DIR", "models"))
    model_dir.mkdir(parents=True, exist_ok=True)

    pre_minutes = int(os.environ.get("PRE_ACTION_MIN", 2))
    post_minutes = int(os.environ.get("POST_ACTION_MIN", 20))
    ratio = int(os.environ.get("NO_ACTION_RATIO", 50))

    raw_readings = load_data(readings_path)

    # -------------------- Preprocessing --------------------
    expanded = expand_action_labels(
        raw_readings,
        pre_minutes=pre_minutes,
        post_minutes=post_minutes,
    )

    X, y, feature_names = align_features(expanded)

    print(f"\nApplying no_action downsampling (ratio {ratio}:1)")
    before = Counter(y)
    X, y = downsample_no_action(X, y, ratio)
    after = Counter(y)

    print("Label distribution before downsampling:", before)
    print("Label distribution after downsampling: ", after)

    # -------------------- Stage 1 --------------------
    y_stage1 = ["event" if lbl != "no_action" else "no_action" for lbl in y]

    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y_stage1,
        test_size=0.2,
        stratify=y_stage1,
        random_state=42,
    )

    print("\n=== Stage 1: Event Detection ===")
    models1 = make_models()
    trained1, metrics1 = {}, {}

    for name, model in models1.items():
        trained, m = train_and_score(model, Xtr, ytr, Xte, yte)
        trained1[name] = trained
        metrics1[name] = m
        print(f"\n{name}")
        print(classification_report(yte, trained.predict(Xte)))

    weights1 = compute_weights(metrics1)

    # -------------------- Stage 2 --------------------
    X_events = [X[i] for i, lbl in enumerate(y) if lbl != "no_action"]
    y_events = [lbl for lbl in y if lbl != "no_action"]

    Xtr, Xte, ytr, yte = train_test_split(
        X_events,
        y_events,
        test_size=0.2,
        random_state=42,
    )

    print("\n=== Stage 2: Event Classification ===")
    models2 = make_models()
    trained2, metrics2 = {}, {}

    for name, model in models2.items():
        trained, m = train_and_score(model, Xtr, ytr, Xte, yte)
        trained2[name] = trained
        metrics2[name] = m
        print(f"\n{name}")
        print(classification_report(yte, trained.predict(Xte)))

    weights2 = compute_weights(metrics2)

    # -------------------- Save model artifacts --------------------

# Full bundle (auto mode)
    bundle = {
        "stage1": {
            "models": trained1,
            "weights": weights1,
        },
        "stage2": {
            "models": trained2,
            "weights": weights2,
        },
        "feature_names": feature_names,
    }

    joblib.dump(bundle, model_dir / "bundle.pkl")

    # Stage 1 only (event detection)
    joblib.dump(
        {
            "models": trained1,
            "weights": weights1,
            "feature_names": feature_names,
        },
        model_dir / "stage1.pkl",
    )

    # Stage 2 only (event classification)
    joblib.dump(
        {
            "models": trained2,
            "weights": weights2,
            "feature_names": feature_names,
        },
        model_dir / "stage2.pkl",
    )

    print("\nSaved model artifacts:")
    print(" - bundle.pkl (two-stage pipeline)")
    print(" - stage1.pkl (event detection only)")
    print(" - stage2.pkl (event classification only)")

    # -------------------- Save model report --------------------
    model_report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "preprocessing": {
            "temporal_label_expansion": {
                "pre_minutes": pre_minutes,
                "post_minutes": post_minutes,
            },
            "no_action_ratio": ratio,
        },
        "features": {
            "count": len(feature_names),
            "names": feature_names,
        },
        "stage_1_event_detection": {
            "labels": dict(Counter(y_stage1)),
            "models": {
                name: {
                    "accuracy": metrics1[name]["accuracy"],
                    "macro_f1": metrics1[name]["macro_f1"],
                    "score": metrics1[name]["score"],
                    "weight": weights1[name],
                }
                for name in metrics1
            },
        },
        "stage_2_event_classification": {
            "labels": dict(Counter(y_events)),
            "models": {
                name: {
                    "accuracy": metrics2[name]["accuracy"],
                    "macro_f1": metrics2[name]["macro_f1"],
                    "score": metrics2[name]["score"],
                    "weight": weights2[name],
                }
                for name in metrics2
            },
        },
    }

    with (model_dir / "model_report.json").open("w", encoding="utf-8") as f:
        json.dump(model_report, f, indent=2)

    print("\nTraining complete.")
    


if __name__ == "__main__":
    main()
