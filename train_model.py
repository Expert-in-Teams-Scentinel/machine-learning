#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
from collections import Counter

import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def load_data(json_path: str):
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Could not find {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    X, y = [], []
    for row in data:
        metrics = row.get("metrics", {}) or {}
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
    counts = Counter(labels)
    return all(c >= 2 for c in counts.values())


def train_and_eval(name, model, X_train, y_train, X_test, y_test):
    print(f"\n=== Training {name} ===")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print(f"--- {name} classification report ---")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"{name} accuracy:   {acc:.4f}")
    print(f"{name} macro F1:    {macro_f1:.4f}")

    # combined score for weighting
    score = 0.5 * acc + 0.5 * macro_f1

    return model, {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "score": score,
    }


def compute_weights(metrics_dict, model_names):
    """
    Turn per-model scores into normalized weights for biased voting.
    weight_i = score_i / sum(scores)
    If scores are missing or zero, fall back to tiny positive values.
    """
    scores = {name: metrics_dict[name]["score"] for name in model_names}

    min_pos = 1e-6
    raw = {name: max(score if score is not None else 0.0, min_pos)
           for name, score in scores.items()}
    total = sum(raw.values())
    weights = {name: raw[name] / total for name in model_names}
    return weights


def main():
    json_path = os.environ.get("READINGS_PATH", "readings.json")
    out_dir = Path(os.environ.get("MODEL_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- load data ----------
    X_raw, y = load_data(json_path)

    if not X_raw:
        print("No training data found (no metrics/action). Exiting.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(X_raw)} samples from {json_path}")
    label_counts = Counter(y)
    print("Label distribution:", label_counts)

    print("\nExample data (first 2 samples):")
    for i, (metrics, label) in enumerate(zip(X_raw, y)):
        print(f"Sample {i+1} → action='{label}' | metrics={json.dumps(metrics, indent=2)}")
        if i == 1:
            break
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
        print("Not enough samples to create a reasonable test set. "
              "Will train on full data and use equal weights.")
        X_train, y_train = X, y
        X_test, y_test = None, None
        can_evaluate = False

    # ---------- define models ----------
    models_def = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=42,
        ),
        "logistic_regression": make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            LogisticRegression(
                max_iter=2000,
                multi_class="multinomial",
                class_weight="balanced",
                solver="lbfgs",
                random_state=42,
            ),
        ),
    }

    trained_eval_models = {}
    metrics = {}
    model_order = ["random_forest", "gradient_boosting", "logistic_regression"]

    # ---------- train & evaluate (for weights) ----------
    if can_evaluate:
        for name in model_order:
            model = models_def[name]
            trained, m = train_and_eval(
                name=name,
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            )
            trained_eval_models[name] = trained
            metrics[name] = m

        # compute bias weights from scores
        weights = compute_weights(metrics, model_order)
    else:
        # no proper eval → equal weights
        print("\nSkipping evaluation, using equal weights for all models.")
        metrics = {
            name: {"accuracy": None, "macro_f1": None, "score": None}
            for name in model_order
        }
        weights = {name: 1.0 / len(model_order) for name in model_order}

    # ---------- print Markdown-style summary for CI logs ----------
    print("\n=== Model Evaluation Summary (Markdown table) ===")
    print("| Model | Accuracy | Macro F1 | Score | Weight |")
    print("|-------|----------|----------|-------|--------|")

    def fmt(x):
        return "n/a" if x is None else f"{x:.4f}"

    for name in model_order:
        m = metrics[name]
        w = weights[name]
        acc = m["accuracy"]
        macro_f1 = m["macro_f1"]
        score = m["score"]
        print(
            f"| {name} | {fmt(acc)} | {fmt(macro_f1)} | {fmt(score)} | {w:.3f} |"
        )
    print("===============================================")

    print("\nModel bias weights (used in ensemble):")
    for name in model_order:
        w = weights[name]
        s = metrics[name]["score"]
        print(f"  {name}: weight={w:.3f}, score={s}")

    # ---------- final training on FULL dataset ----------
    print("\nRetraining all models on FULL dataset for deployment...")
    final_models = {}
    for name in model_order:
        model = models_def[name]
        model.fit(X, y)
        final_models[name] = model

        # save individual model file
        path = out_dir / f"{name}.pkl"
        joblib.dump(
            {
                "model": model,
                "feature_names": feature_names,
                "label_counts": dict(label_counts),
                "metrics": metrics[name],
                "weight": weights[name],
            },
            path,
        )
        print(f"Saved {name} to {path}")

    # ---------- save bundled artifact ----------
    bundle = {
        "models": final_models,          # trained on full data
        "feature_names": feature_names,
        "label_counts": dict(label_counts),
        "metrics": metrics,
        "weights": weights,
        "default_order": model_order,
    }
    bundle_path = out_dir / "models_bundle.pkl"
    joblib.dump(bundle, bundle_path)
    print(f"Saved bundled models (with weights) to {bundle_path}")

    # ---------- save JSON report for dashboards ----------
    report = {
        "label_counts": dict(label_counts),
        "model_order": model_order,
        "metrics": metrics,
        "weights": weights,
    }
    report_path = out_dir / "model_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved metrics/weights report to {report_path}")


if __name__ == "__main__":
    main()
