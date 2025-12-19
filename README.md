predict.py models/bundle.pkl reading.json auto
python train_model.py
NO_ACTION_RATIO=50 MODEL_DIR=models python train_model.py

python predict.py models/models_bundle.pkl new_readings.json

NO_ACTION_RATIO controls the downsampling of no_action within the dataset, can be 50 100 200

50:1?

Large enough to preserve majority variability

Small enough to force the model to learn event signals

Very stable for tree models and logistic regression

Common sweet spot for rare-event detection

“Given extreme class imbalance, we introduced a controlled downsampling mechanism that caps the number of majority-class samples relative to minority events. This preserves real event data while preventing majority dominance during training.”
INAINTE CU 2 MIN, DUPA INCIDENT CU 20 MIN SA FIE 


1. **The training pipeline (`train_model.py`)**
2. **The inference/ensemble layer (`predict_all.py`)**
3. **The CI/ops integration (GitHub Actions + artifacts + reports)**

---

## 1. `train_model.py` — training & evaluation pipeline

### 1.1 What it is

A self-contained training script that:

* Ingests labeled sensor data from `readings.json`
* Trains **three different classifiers**:

  * Random Forest
  * Gradient Boosting
  * Logistic Regression (+ scaling)
* Evaluates them on a held-out test set (when possible)
* Computes **bias weights** based on performance
* Retrains all models on **all available data**
* Saves:

  * Individual model pickles
  * A bundled `models_bundle.pkl` (for serving)
  * A `model_report.json` (for monitoring/analytics)
  * A Markdown metrics table into logs (for humans)

data → models → metrics → deployable artifacts.

---

### 1.2 What it does step by step

**a) Load & flatten labeled data**

```python
X_raw, y = load_data(json_path)
```

* Reads `readings.json` (a list of records).
* For each record:

  * Extracts `row["metrics"]`, which is a dict of features.
  * Pops out `metrics["action"]` → the label.
  * Leaves the rest of `metrics` as features.
* Returns:

  * `X_raw`: list of dicts `{metric_name: value, ...}`
  * `y`: list of labels (`"no_action"`, `"poop"`, …)

This keeps feature extraction very close to the raw data structure.

---

**b) Align metrics into a feature matrix**

```python
X, feature_names = align_features(X_raw)
```

* Collects **all metric keys** across all samples.
* Sorts them into a stable `feature_names` list.
* For each sample:

  * Builds a list `[sample.get(name, 0) for name in feature_names]`.
* Result: a numeric `X` matrix (list of lists) with consistent column order.

Why this matters:
It guarantees that **train and predict** use the **same feature ordering**, no matter how the raw JSON is structured or if some features are missing in some rows.

---

**c) Decide whether we can safely evaluate**

```python
if can_stratify(y) and len(y) >= 10:
    # stratified split
elif len(y) >= 10:
    # non-stratified split
else:
    # train on full data, equal weights
```

* `can_stratify(y)` checks that **every class appears at least twice**.
* If enough data:

  * Stratified train/test split: preserve class distribution in both sets.
* If not enough:

  * Train on full data and **skip evaluation**, fall back to equal weights.

This is defensive: avoids crashes and nonsense evaluation when you only have a few labeled events.

---

**d) Define models**

```python
models_def = {
    "random_forest": RandomForestClassifier(...),
    "gradient_boosting": GradientBoostingClassifier(...),
    "logistic_regression": make_pipeline(StandardScaler(...), LogisticRegression(...)),
}
```

* RF: `n_estimators=200`, `class_weight="balanced"`, `n_jobs=-1`.
* GB: strong non-linear learner, default settings but fixed `random_state`.
* LR: wrapped in a `StandardScaler` pipeline, `multinomial`, `class_weight="balanced"`.

Each model represents a different learning bias:

* RF/GB: non-linear, tree-based, good for tabular sensor data.
* LR: linear baseline; a sanity check and an interpretable reference.

---

**e) Train & evaluate models to derive metrics and a score**

```python
trained, m = train_and_eval(...)
```

Inside `train_and_eval`:

* `model.fit(X_train, y_train)`
* `y_pred = model.predict(X_test)`
* Computes:

  * `accuracy`
  * `macro_f1` (treats all classes equally, good for imbalance)
* Then defines a scalar **score**:

```python
score = 0.5 * acc + 0.5 * macro_f1
```

This score balances:

* **Accuracy** (overall correctness, dominated by frequent class `"no_action"`)
* **Macro F1** (how well rare classes are handled)

So a model that only predicts `"no_action"` might have high accuracy but poor macro F1; its overall `score` will be lower.

All metrics are stored:

```python
metrics[name] = {
    "accuracy": acc,
    "macro_f1": macro_f1,
    "score": score,
}
```

---

**f) Turn metrics into bias weights**

```python
weights = compute_weights(metrics, model_order)
```

`compute_weights` does:

* For each model: use its `score` (`accuracy+macro_f1`).
* Clamp non-positive scores to a tiny positive number to avoid division by zero.
* Normalize:

```python
weight_i = score_i / sum(scores)
```

So if RF is clearly better, it gets the largest weight; LR gets a smaller one.
These weights will control **how much each model influences the final prediction**.

---

**g) Print a Markdown table**

```text
| Model | Accuracy | Macro F1 | Score | Weight |
|-------|----------|----------|-------|--------|
| random_forest | 0.9100 | 0.7700 | 0.8400 | 0.420 |
...
```

This is just a nice DX/UX feature: anyone reading CI logs can:

* See quickly which model is best.
* Copy-paste the table into docs or Slack.

---

**h) Retrain all models on the full dataset for deployment**

After we’re done evaluating on train/test:

```python
for name in model_order:
    model = models_def[name]
    model.fit(X, y)
    final_models[name] = model
```

Why retrain on full dataset?

* Evaluation is done on 80% train / 20% test.
* For deployment, you want to use **all available data** to maximize model performance.
* You still keep the evaluation metrics from the earlier split.

Each individual model `.pkl` file includes:

* `model`
* `feature_names`
* `label_counts`
* `metrics` (accuracy, macro F1, score)
* `weight` (the bias weight used in ensemble)

And `models_bundle.pkl` includes:

* All trained models
* `feature_names`
* `label_counts`
* `metrics` for each model
* `weights` used in ensemble
* `default_order` (for tie-breaking in voting)

---

**i) Save `model_report.json` for dashboards**

```python
report = {
    "label_counts": dict(label_counts),
    "model_order": model_order,
    "metrics": metrics,
    "weights": weights,
}
```

This is the **machine-readable** summary of model health.

* You can plot model scores over time.
* Detect data drift (label distribution changes).
* See if a model’s performance is degrading.

---

## 2. `predict_all.py` — the weighted ensemble predictor

### 2.1 What it is

A small library/CLI script that:

* Loads `models_bundle.pkl`
* For any new reading (`metrics` dict):

  * Feeds it into all three models
  * Collects their predictions
  * Applies the **bias weights** from training
  * Returns:

    * per-model predictions
    * per-label weighted scores
    * final weighted-majority label

You can:

* Use it from the command line.
* Or import its core function into the backend API.

---

### 2.2 How it does it

**a) Load bundle and weights**

```python
models, feature_names, order, weights = load_bundle(bundle_path)
```

* Loads `models_bundle.pkl`.
* Returns:

  * `models`: dict of model_name → estimator
  * `feature_names`: feature ordering used in training
  * `order`: model order (RF, GB, LR)
  * `weights`: bias scores per model

If weights are missing, it falls back to equal weights (defensive design).

---

**b) Turn metrics dict into feature vector**

```python
X = [[metrics.get(name, 0) for name in feature_names]]
```

This mirrors `align_features` logic from training:

* Keeps the same `feature_names` ordering.
* Fills missing features with 0.
* Ensures the model sees the data in the **exact same structure** as during training.

---

**c) Get per-model predictions**

```python
for name, model in models.items():
    preds[name] = model.predict(X)[0]
```

You end up with something like:

```python
{
  "random_forest": "poop",
  "gradient_boosting": "poop",
  "logistic_regression": "no_action"
}
```

---

**d) Weighted voting**

```python
vote_scores[label] += weights[model_name]
```

* For each model:

  * Get its label prediction.
  * Add its weight to the total for that label.

Example:

* RF → `"poop"`, weight 0.42
* GB → `"poop"`, weight 0.38
* LR → `"no_action"`, weight 0.20

Then:

```text
poop: 0.42 + 0.38 = 0.80
no_action: 0.20
```

Highest score wins → `"poop"`.

Tie-breaking: if two labels have the same total weight, it picks the one predicted by the earlier model in `order` (usually RF first).

This is exactly what is described as “bias more on the best model”:

* The best model has the **largest weight** and dominates conflicts.

---

### 2.3 Why this ensemble approach is strong for our scenario

* Dataset is small and **imbalanced**.
* A single model may overfit or behave weirdly for rare classes.
* Having 3 different models:

  * spreads the risk of overfitting
  * captures different patterns
  * and the **evaluation-based weighting** ensures that the model with the best track record gets more say.

We are basically doing a **stackless stacking / weighted voting** ensemble, which is a very standard and effective strategy in practical ML competitions and production systems.

---

## 3. CI/CD & Ops — GitHub Actions + artifacts

### 3.1 What the workflow is

* A GitHub Actions workflow that:

  * Runs on code/data changes or manually.
  * Installs dependencies (`scikit-learn`, `joblib`).
  * Runs `train_model.py` with `MODEL_DIR=models`.
  * Uploads the entire `models/` directory as an artifact:

    * individual `.pkl` models
    * `models_bundle.pkl`
    * `model_report.json`

This makes the ML pipeline:

* **Reproducible**: same code, same data → same models.
* **Versioned**: every CI run has its own artifact.
* **Portable**:  backend can download the artifact and use the models.

---

### 3.2 Why this is a strong design

* Training is automated and lives next to the code & data.
* we get metrics + weights in the logs **every run**.
* We get a structured JSON report for dashboards or automated checks.
* We can add gates like:

  * “fail deployment if best model accuracy < threshold”
  * “send alert if macro F1 drops too much”

---

## 4. Why this setup is “the best” *for our context* (and what that really means)

“Best” is always relative, so let’s be explicit:

For **our current constraints**:

* Small, imbalanced labeled dataset
* Tabular sensor metrics
* Need to run in CI (GitHub Actions)
* Need multiple models and an ensemble
* Need human-friendly and machine-friendly reports
* Need a path to backend integration

…this design hits a sweet spot:

1. **Robustness to bad data**

   * `can_stratify` check avoids brittle errors.
   * Falls back to equal weights when evaluation isn’t possible.
   * Class balancing in RF and LR.

2. **Traceability**

   * Metrics per model are logged and stored in JSON.
   * Weight computation is transparent and reproducible.
   * Markdown table makes it trivial to share and discuss results.

3. **Flexibility**

   * Easy to add a 4th or 5th model later.
   * Easy to change scoring formula (e.g., give macro F1 more weight).
   * Easy to plug into backend via `predict.py`.

4. **Correct handling of features**

   * Explicit `feature_names` stored and reused.
   * Robust to missing metrics in new data.
   * Aligns train & inference perfectly.

5. **Ensemble done right**

   * Not just majority vote: **performance-weighted voting**.
   * Better models naturally dominate the final decision.
   * Weak models still contribute in edge cases without dominating.

6. **Ops-ready**

   * GitHub Actions + artifacts gives you a lightweight “model registry”.
   * `model_report.json` lets you build monitoring around the model.

So it’s not “the best ML system in general”, but it’s **a very solid, production-lean, data-constrained design** for our current problem.
