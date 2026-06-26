from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import settings
from src.feature_engineering.extractor import FeatureExtractor
from src.preprocessing.preprocessor import BiosignalPreprocessor

try:  # pragma: no cover - optional dependency
    from tensorflow.keras.models import load_model
except Exception:  # pragma: no cover
    load_model = None


@dataclass
class PredictionService:
    preprocessor: BiosignalPreprocessor = field(default_factory=BiosignalPreprocessor)
    extractor: FeatureExtractor = field(default_factory=FeatureExtractor)

    def predict_records(self, model_name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        model_dir = settings.model_dir / model_name
        model_path = model_dir / "model.joblib"
        keras_path = model_dir / "model.keras"
        if keras_path.exists():
            if load_model is None:
                raise ImportError("TensorFlow is required to load deep learning models")
            model = load_model(keras_path)
            scaler = joblib.load(model_dir / "scaler.joblib") if (model_dir / "scaler.joblib").exists() else None
        else:
            model = joblib.load(model_path)
            scaler = None
        label_encoder = joblib.load(model_dir / "label_encoder.joblib")
        features = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))

        df = pd.DataFrame(records)
        df = self.preprocessor.clean_dataframe(df)
        if df.select_dtypes(include=["number"]).empty:
            raise ValueError("Prediction payload must contain numeric biosignal fields")
        X, _ = self.extractor.transform(df)
        X = X.reindex(columns=features, fill_value=0.0)
        if scaler is not None:
            X = pd.DataFrame(scaler.transform(X), columns=features)

        if keras_path.exists():
            probabilities = model.predict(X, verbose=0)[0]
            predicted = int(probabilities.argmax())
        else:
            probabilities = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
            predicted = model.predict(X)[0]
        predicted_label = label_encoder.inverse_transform([predicted])[0]
        probability_map = {}
        if probabilities is not None:
            for label, probability in zip(label_encoder.classes_, probabilities):
                probability_map[str(label)] = float(probability)
        return {
            "predicted_class": str(predicted_label),
            "probabilities": probability_map,
            "confidence": float(max(probabilities)) if probabilities is not None else None,
            "input_records": len(records),
        }

    def predict_batch(self, model_name: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        model_dir = settings.model_dir / model_name
        model_path = model_dir / "model.joblib"
        keras_path = model_dir / "model.keras"
        if keras_path.exists():
            if load_model is None:
                raise ImportError("TensorFlow is required to load deep learning models")
            model = load_model(keras_path)
            scaler = joblib.load(model_dir / "scaler.joblib") if (model_dir / "scaler.joblib").exists() else None
        else:
            model = joblib.load(model_path)
            scaler = None
        label_encoder = joblib.load(model_dir / "label_encoder.joblib")
        features = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))

        df = pd.DataFrame(records)
        df = self.preprocessor.clean_dataframe(df)
        cleaned_records = df.to_dict(orient="records")
        X, _ = self.extractor.transform(df)
        X = X.reindex(columns=features, fill_value=0.0)
        if scaler is not None:
            X = pd.DataFrame(scaler.transform(X), columns=features)

        if keras_path.exists():
            all_probabilities = model.predict(X, verbose=0)
            predicted_indices = all_probabilities.argmax(axis=1)
        else:
            all_probabilities = model.predict_proba(X) if hasattr(model, "predict_proba") else None
            predicted_indices = model.predict(X)

        results: list[dict[str, Any]] = []
        for idx, record in enumerate(cleaned_records):
            probabilities = None
            if keras_path.exists():
                probabilities = all_probabilities[idx]
            elif all_probabilities is not None:
                probabilities = all_probabilities[idx]
            predicted = int(predicted_indices[idx])
            predicted_label = label_encoder.inverse_transform([predicted])[0]
            probability_map = {}
            if probabilities is not None:
                for label, probability in zip(label_encoder.classes_, probabilities):
                    probability_map[str(label)] = float(probability)
            results.append(
                {
                    "predicted_class": str(predicted_label),
                    "probabilities": probability_map,
                    "confidence": float(max(probabilities)) if probabilities is not None else None,
                    "record_index": idx,
                }
            )
        return results
