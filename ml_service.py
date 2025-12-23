from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import joblib
import numpy as np

# usage
#model = TwoStageModel.load("src/machine-learning/models/bundle.pkl")
#result = model.predict(metrics=incoming_reading["metrics"], mode="auto")
#print(result.prediction)


Mode = Literal["stage1", "stage2", "auto"]


def _align_features(metrics: Dict[str, Any], feature_names: list[str]) -> np.ndarray:
    return np.array([[float(metrics.get(f, 0) or 0) for f in feature_names]], dtype=float)


def _weighted_vote(preds: Dict[str, str], weights: Dict[str, float]) -> Tuple[str, Dict[str, float]]:
    scores = defaultdict(float)
    for model_name, label in preds.items():
        scores[label] += float(weights.get(model_name, 0.0))
    decision = max(scores.items(), key=lambda x: x[1])[0]
    return decision, dict(scores)


@dataclass(frozen=True)
class PredictionResult:
    prediction: str
    mode: Mode
    stage: int
    details: Dict[str, Any]


class TwoStageModel:
    """
    Loads either:
      - bundle.pkl (contains stage1 + stage2)
      - stage1.pkl
      - stage2.pkl
    and provides predict(mode=...).
    """

    def __init__(self, artifact: Dict[str, Any], artifact_type: str):
        self.artifact = artifact
        self.artifact_type = artifact_type

    @classmethod
    def load(cls, pkl_path: str | Path) -> "TwoStageModel":
        pkl_path = Path(pkl_path)
        artifact = joblib.load(pkl_path)

        # Heuristic detection of artifact type
        if "stage1" in artifact and "stage2" in artifact:
            artifact_type = "bundle"
        elif "models" in artifact and "weights" in artifact:
            # stage1.pkl or stage2.pkl (both share structure)
            artifact_type = "single_stage"
        else:
            raise ValueError("Unknown model artifact structure")

        return cls(artifact=artifact, artifact_type=artifact_type)

    def predict(self, metrics: Dict[str, Any], mode: Mode = "auto") -> PredictionResult:
        if mode == "auto":
            if self.artifact_type != "bundle":
                raise ValueError("auto mode requires bundle.pkl")
            return self._predict_auto(metrics)

        if mode in ("stage1", "stage2"):
            return self._predict_single_stage(metrics, mode)

        raise ValueError("Invalid mode")

    def _predict_single_stage(self, metrics: Dict[str, Any], mode: Mode) -> PredictionResult:
        if self.artifact_type == "bundle":
            stage_art = self.artifact[mode]  # stage1 or stage2
            feature_names = self.artifact["feature_names"]
        else:
            stage_art = self.artifact
            feature_names = stage_art["feature_names"]

        X = _align_features(metrics, feature_names)

        preds: Dict[str, str] = {name: model.predict(X)[0] for name, model in stage_art["models"].items()}
        decision, scores = _weighted_vote(preds, stage_art["weights"])

        return PredictionResult(
            prediction=decision,
            mode=mode,
            stage=1 if mode == "stage1" else 2,
            details={
                "model_predictions": preds,
                "vote_scores": scores,
                "weights": stage_art["weights"],
            },
        )

    def _predict_auto(self, metrics: Dict[str, Any]) -> PredictionResult:
        feature_names = self.artifact["feature_names"]
        X = _align_features(metrics, feature_names)

        # Stage 1
        s1 = self.artifact["stage1"]
        s1_preds = {name: model.predict(X)[0] for name, model in s1["models"].items()}
        s1_decision, s1_scores = _weighted_vote(s1_preds, s1["weights"])

        if s1_decision == "no_action":
            return PredictionResult(
                prediction="no_action",
                mode="auto",
                stage=1,
                details={
                    "stage1": {"model_predictions": s1_preds, "vote_scores": s1_scores, "weights": s1["weights"]},
                },
            )

        # Stage 2
        s2 = self.artifact["stage2"]
        s2_preds = {name: model.predict(X)[0] for name, model in s2["models"].items()}
        s2_decision, s2_scores = _weighted_vote(s2_preds, s2["weights"])

        return PredictionResult(
            prediction=s2_decision,
            mode="auto",
            stage=2,
            details={
                "stage1": {"model_predictions": s1_preds, "vote_scores": s1_scores, "weights": s1["weights"]},
                "stage2": {"model_predictions": s2_preds, "vote_scores": s2_scores, "weights": s2["weights"]},
            },
        )

