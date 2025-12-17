#!/usr/bin/env python3
import json
import os
import sys
import random
from pathlib import Path
from collections import Counter

import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_data(json_path, *, require_training_flag=False):
    """
    Loads readings.json (top-level list[dict]) where:
      - row["metrics"] is a dict of features
      - row["metrics"]["action"] is the label
      - row["metrics"]["training"] optionally indicates training rows

    Returns:
      X_raw: list[dict] numeric feature dicts (action/training removed)
      y:     list[str] labels
    """
    path = Path(json_path)
    if not path.exists():
        print(f"ERROR: {json_path} not found.", file=sys.stderr)
        return [], []

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        print(f"ERROR: Expected top-level list in {json_path}, got {type(data)}", file=sys.stderr)
        return [], []

    X_raw, y = [], []
    skipped = 0

    for row in data:
        if not isinstance(row, dict):
            skipped += 1
            continue

        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            skipped += 1
            continue

        if require_training_flag and metrics.get("training") is not True:
            skipped += 1
            continue

        label = metrics.get("action")
        if label is None:
            skipped += 1
            continue

        feats = dict(metrics)
        feats.pop("action", None)
        feats.pop("training", None)

        X_raw.append(feats)
        y.append(str(label))

    if not X_raw:
        example_keys = sorted(list(data[0].keys())) if data and isinstance(data[0], dict) else None
        metrics_keys = (
            sorted(list(data[0].get("metrics", {}).keys()))
            if example_keys and isinstance(data[0].get("metrics"), dict)
            else None
        )
        print("DEBUG: Parsed 0 rows.", file=sys.stderr)
        print(f"DEBUG: Example row keys: {example_keys}", file=sys.stderr)
        print(f"DEBUG: Example metrics keys: {metrics_keys}", file=sys.stderr)
        print("DEBUG: Expected row['metrics']['action'] to exist.", file=sys.stderr)
    else:
        print(f"Loaded {len(X_raw)} rows (skipped {skipped})")

    return X_raw, y


def align_features(X_raw):
    keys = set()
    for d in X_raw:
        keys.update(d.keys())
    feature_names = sorted(keys)

    X = []
    for d in X_raw:
        row = []
        for k in feature_names:
            v = d.get(k, 0.0)
            try:
                row.append(float(v))
            except Exception:
                row.append(0.0)
        X.append(row)

    return X, feature_names


def can_stratify(y):
    c = Counter(y)
    return all(v >= 2 for v in c.values())


def train_and_eval(name, model, X_train, y_train, X_test, y_test, *, no_action_label="no_action"):
    """
    Fit model, evaluate, return metrics dict.
    Also prints an "event-only" evaluation slice (y != no_action_label).
    """
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    macro = f1_score(y_test, preds, average="macro", zero_division=0)
    score = 0.4 * acc + 0.6 * macro

    print(f"\n=== {name} ===")
    print(f"accuracy={acc:.6f}  macro_f1={macro:.6f}  score={score:.6f}")
    print(classification_report(y_test, preds, zero_division=0))

    # --- Event-only slice (so you can see whether events are ever detected) ---
    idx_event = [i for i, lbl in enumerate(y_test) if lbl != no_action_label]
    if idx_event:
        y_test_ev = [y_test[i] for i in idx_event]
        preds_ev = [preds[i] for i in idx_event]
        print(f"\n--- {name}: EVENT-ONLY EVAL (excluding '{no_action_label}') ---")
        print(f"Event-only samples: {len(idx_event)} | True dist: {Counter(y_test_ev)} | Pred dist: {Counter(preds_ev)}")
        print(classification_report(y_test_ev, preds_ev, zero_division=0))
    else:
        print(f"\n--- {name}: EVENT-ONLY EVAL ---")
        print("No event samples in y_test (nothing to evaluate).")

    return {"accuracy": acc, "macro_f1": macro, "score": score}


def compute_weights(metrics_dict, model_names):
    min_pos = 1e-6
    raw = {name: max(float(metrics_dict[name]["score"]), min_pos) for name in model_names}
    total = sum(raw.values())
    return {name: raw[name] / total for name in model_names}


def _subset_X_y(X, y, indices):
    try:
        return X[indices], [y[i] for i in indices]
    except Exception:
        return [X[i] for i in indices], [y[i] for i in indices]


def downsample_no_action(X, y, ratio, no_action_label="no_action", seed=42):
    idx_no = [i for i, lbl in enumerate(y) if lbl == no_action_label]
    idx_ev = [i for i, lbl in enumerate(y) if lbl != no_action_label]

    n_events = len(idx_ev)
    if n_events == 0:
        return X, y

    target_no = min(len(idx_no), int(ratio) * n_events)

    rng = random.Random(seed)
    keep_no = rng.sample(idx_no, target_no) if target_no < len(idx_no) else idx_no[:]
    keep = idx_ev + keep_no
    rng.shuffle(keep)

    return _subset_X_y(X, y, keep)


def main():
    json_path = os.environ.get("READINGS_PATH", "readings.json")
    out_dir = Path(os.environ.get("MODEL_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)

    no_action_ratio = int(os.environ.get("NO_ACTION_RATIO", "0"))  # 0 disables downsampling
    no_action_label = os.environ.get("NO_ACTION_LABEL", "no_action")
    resample_seed = int(os.environ.get("RESAMPLE_SEED", "42"))

    require_training_flag = os.environ.get("REQUIRE_TRAINING_FLAG", "0").strip().lower() in ("1", "true", "yes")

    # ---------- load data ----------
    X_raw, y = load_data(json_path, require_training_flag=require_training_flag)
    if not X_raw:
        print("No training data found (no metrics/action). Exiting.", file=sys.stderr)
        sys.exit(1)

    label_counts_original = Counter(y)

    print(f"Loaded {len(X_raw)} samples from {json_path}")
    print("Label distribution (loaded):", label_counts_original)
    print(f"REQUIRE_TRAINING_FLAG={int(require_training_flag)}")

    print("\nExample parsed data (first 2 samples):")
    for i in range(min(2, len(X_raw))):
        print(f"Sample {i+1} → action='{y[i]}' | features_keys={list(X_raw[i].keys())[:10]} ...")
    print("---------------------------------------------")

    X, feature_names = align_features(X_raw)

    # ---------- create train/test for evaluation ----------
    if can_stratify(y) and len(y) >= 10:
        print("Using stratified train/test split for evaluation.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        can_evaluate = True
    elif len(y) >= 10:
        print("Using non-stratified train/test split for evaluation.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        can_evaluate = True
    else:
        print(
            "Not enough samples to create a reasonable test set. "
            "Will train on full data and use equal weights."
        )
        X_train, y_train = X, y
        X_test, y_test = None, None
        can_evaluate = False

    # ---------- optional downsampling of majority class (TRAIN ONLY) ----------
    label_counts_train_split_before = Counter(y_train)
    if no_action_ratio > 0:
        X_train, y_train = downsample_no_action(
            X_train,
            y_train,
            ratio=no_action_ratio,
            no_action_label=no_action_label,
            seed=resample_seed,
        )
        print(f"Applied NO_ACTION_RATIO={no_action_ratio} on training split (label='{no_action_label}').")
        print("Train label distribution before:", label_counts_train_split_before)
        print("Train label distribution after :", Counter(y_train))

    label_counts_train_split = Counter(y_train)

    # ---------- define models (1) add class_weight for RF/LR ----------
    models_def = {
        # (1) RandomForest: cost-sensitive via balanced_subsample
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced_subsample",
        ),
        # GradientBoosting: no class_weight parameter in this sklearn model
        "gradient_boosting": GradientBoostingClassifier(
            random_state=42,
        ),
        # (1) LogisticRegression: scale + class_weight balanced
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=10000,
                class_weight="balanced",
            ),
        ),
    }
    model_order = ["random_forest", "gradient_boosting", "logistic_regression"]

    # ---------- train & evaluate (for weights) ----------
    metrics = {}
    if can_evaluate:
        for name in model_order:
            metrics[name] = train_and_eval(
                name=name,
                model=models_def[name],
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                no_action_label=no_action_label,
            )
        weights = compute_weights(metrics, model_order)
    else:
        print("\nSkipping evaluation, using equal weights for all models.")
        metrics = {name: {"accuracy": None, "macro_f1": None, "score": 1.0} for name in model_order}
        weights = {name: 1.0 / len(model_order) for name in model_order}

    print("\nModel weights:", weights)

    # ---------- retrain models for deployment ----------
    print("\nRetraining all models on FINAL training set for deployment...")

    X_final, y_final = X, y
    label_counts_final_before = Counter(y_final)

    if no_action_ratio > 0:
        X_final, y_final = downsample_no_action(
            X_final,
            y_final,
            ratio=no_action_ratio,
            no_action_label=no_action_label,
            seed=resample_seed,
        )
        print(f"Applied NO_ACTION_RATIO={no_action_ratio} on final fit (label='{no_action_label}').")
        print("Final label distribution before:", label_counts_final_before)
        print("Final label distribution after :", Counter(y_final))

    label_counts_final = Counter(y_final)
    label_counts_to_save = dict(label_counts_final)

    for name in model_order:
        model = models_def[name]
        model.fit(X_final, y_final)

        path = out_dir / f"{name}.pkl"
        joblib.dump(
            {
                "model": model,
                "feature_names": feature_names,
                "label_counts": label_counts_to_save,  # FINAL fit distribution
                "label_counts_original": dict(label_counts_original),
                "label_counts_train_split": dict(label_counts_train_split),
                "label_counts_final": dict(label_counts_final),
                "metrics": metrics[name],
                "weight": weights[name],
                "no_action_ratio": no_action_ratio,
                "no_action_label": no_action_label,
                "resample_seed": resample_seed,
                "require_training_flag": require_training_flag,
            },
            path,
        )
        print(f"Saved {name} model to {path}")

    ensemble_path = out_dir / "ensemble_config.json"
    with ensemble_path.open("w", encoding="utf-8") as f:
        json.dump({"model_order": model_order, "weights": weights}, f, indent=2)
    print(f"Saved ensemble config to {ensemble_path}")

    report = {
        "label_counts": label_counts_to_save,
        "label_counts_original": dict(label_counts_original),
        "label_counts_train_split": dict(label_counts_train_split),
        "label_counts_final": dict(label_counts_final),
        "model_order": model_order,
        "metrics": metrics,
        "weights": weights,
        "no_action_ratio": no_action_ratio,
        "no_action_label": no_action_label,
        "resample_seed": resample_seed,
        "require_training_flag": require_training_flag,
    }
    report_path = out_dir / "model_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved metrics/weights report to {report_path}")


if __name__ == "__main__":
    main()
