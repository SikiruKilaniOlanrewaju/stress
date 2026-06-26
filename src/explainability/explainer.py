from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import settings

try:
    import shap
except Exception:  # pragma: no cover - optional dependency
    shap = None

try:
    import lime.lime_tabular
except Exception:  # pragma: no cover - optional dependency
    lime = None


@dataclass
class ModelExplainer:
    def feature_importance(self, model_name: str) -> dict[str, Any]:
        model_dir = settings.model_dir / model_name
        features_path = model_dir / "features.json"
        if not features_path.exists():
            return {"feature_importance": []}
        features = json.loads(features_path.read_text(encoding="utf-8"))
        model_path = model_dir / "model.joblib"
        if not model_path.exists():
            return {"feature_importance": []}
        model = joblib.load(model_path)
        importance = []
        if hasattr(model, "feature_importances_"):
            importance = [
                {"feature": feature, "importance": float(score)}
                for feature, score in sorted(zip(features, model.feature_importances_), key=lambda x: x[1], reverse=True)
            ]
        elif hasattr(model, "coef_"):
            coef = model.coef_[0] if getattr(model.coef_, "ndim", 1) > 1 else model.coef_
            importance = [
                {"feature": feature, "importance": float(abs(score))}
                for feature, score in sorted(zip(features, coef), key=lambda x: abs(x[1]), reverse=True)
            ]
        return {"feature_importance": importance}

    def shap_summary(self, model_name: str, sample: pd.DataFrame) -> dict[str, Any]:
        if shap is None:
            return {"available": False, "message": "SHAP is not installed"}
        model_dir = settings.model_dir / model_name
        model = joblib.load(model_dir / "model.joblib")
        explainer = shap.Explainer(model)
        explanation = explainer(sample)
        return {"available": True, "values": explanation.values.tolist(), "base_values": explanation.base_values.tolist()}
