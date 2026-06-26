from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import settings

try:  # pragma: no cover - optional dependency
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, LSTM, MaxPooling1D, Reshape
except Exception:  # pragma: no cover
    tf = None


DeepAlgorithm = Literal["ann", "cnn", "lstm"]


@dataclass
class DeepTrainingResult:
    model_name: str
    algorithm: str
    metrics: dict[str, Any]
    feature_names: list[str]
    label_classes: list[str]
    artifacts: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "algorithm": self.algorithm,
            "metrics": self.metrics,
            "feature_names": self.feature_names,
            "label_classes": self.label_classes,
            "artifacts": self.artifacts,
        }


class DeepLearningTrainer:
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        algorithm: DeepAlgorithm,
        model_name: str,
        test_size: float = 0.2,
        random_state: int = 42,
        epochs: int = 20,
        batch_size: int = 16,
    ) -> DeepTrainingResult:
        if tf is None:
            raise ImportError("TensorFlow is not installed")

        encoder = LabelEncoder()
        y_encoded = encoder.fit_transform(y.astype(str))
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled,
            y_encoded,
            test_size=test_size,
            random_state=random_state,
            stratify=y_encoded if len(np.unique(y_encoded)) > 1 else None,
        )

        n_features = X_train.shape[1]
        n_classes = len(encoder.classes_)
        model = self._build_model(algorithm, n_features, n_classes)
        callbacks = [EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
        history = model.fit(
            self._reshape_input(X_train, algorithm),
            y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=callbacks,
        )

        probabilities = model.predict(self._reshape_input(X_test, algorithm), verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        metrics = self._compute_metrics(y_test, predictions, probabilities, encoder.classes_)

        model_dir = settings.model_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save(model_dir / "model.keras")
        joblib.dump(encoder, model_dir / "label_encoder.joblib")
        joblib.dump(scaler, model_dir / "scaler.joblib")
        (model_dir / "features.json").write_text(json.dumps(list(X.columns), indent=2), encoding="utf-8")
        (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
        (model_dir / "history.json").write_text(json.dumps(history.history, indent=2, default=float), encoding="utf-8")

        return DeepTrainingResult(
            model_name=model_name,
            algorithm=algorithm,
            metrics=metrics,
            feature_names=list(X.columns),
            label_classes=list(encoder.classes_),
            artifacts={
                "model_path": str(model_dir / "model.keras"),
                "label_encoder_path": str(model_dir / "label_encoder.joblib"),
                "scaler_path": str(model_dir / "scaler.joblib"),
                "metrics_path": str(model_dir / "metrics.json"),
            },
        )

    def _build_model(self, algorithm: DeepAlgorithm, n_features: int, n_classes: int):
        model = Sequential()
        if algorithm == "ann":
            model.add(Dense(64, activation="relu", input_shape=(n_features,)))
            model.add(Dropout(0.25))
            model.add(Dense(32, activation="relu"))
            model.add(Dense(n_classes, activation="softmax"))
            model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            return model

        if algorithm == "cnn":
            model.add(Reshape((n_features, 1), input_shape=(n_features,)))
            model.add(Conv1D(32, 3, activation="relu", padding="same"))
            model.add(MaxPooling1D())
            model.add(Conv1D(64, 3, activation="relu", padding="same"))
            model.add(Flatten())
            model.add(Dense(64, activation="relu"))
            model.add(Dense(n_classes, activation="softmax"))
            model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            return model

        model.add(Reshape((n_features, 1), input_shape=(n_features,)))
        model.add(LSTM(64, return_sequences=True))
        model.add(LSTM(32))
        model.add(Dense(32, activation="relu"))
        model.add(Dense(n_classes, activation="softmax"))
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def _reshape_input(self, X: np.ndarray, algorithm: DeepAlgorithm) -> np.ndarray:
        if algorithm == "ann":
            return X
        return X.reshape((X.shape[0], X.shape[1], 1))

    def _compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, classes: np.ndarray) -> dict[str, Any]:
        report = classification_report(y_true, y_pred, target_names=[str(c) for c in classes], output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
        roc_auc = None
        try:
            roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
        except Exception:
            roc_auc = None
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": roc_auc,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }
