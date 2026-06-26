from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from src.config import settings
from src.feature_engineering.extractor import FeatureExtractor
from src.training.deep_learning import DeepLearningTrainer

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None


AlgorithmName = Literal["random_forest", "xgboost", "svc", "gradient_boosting", "knn", "lightgbm", "ann", "cnn", "lstm"]


@dataclass
class TrainingResult:
    model_name: str
    algorithm: str
    metrics: dict[str, Any]
    feature_names: list[str]
    label_classes: list[str]
    artifacts: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "algorithm": self.algorithm,
            "metrics": self.metrics,
            "feature_names": self.feature_names,
            "label_classes": self.label_classes,
            "artifacts": self.artifacts,
        }


class ModelTrainer:
    def __init__(self, extractor: FeatureExtractor | None = None) -> None:
        self.extractor = extractor or FeatureExtractor()
        self.deep_trainer = DeepLearningTrainer()

    def _build_estimator(self, algorithm: AlgorithmName, random_state: int) -> Any:
        if algorithm == "random_forest":
            return RandomForestClassifier(n_estimators=200, random_state=random_state)
        if algorithm == "gradient_boosting":
            return GradientBoostingClassifier(random_state=random_state)
        if algorithm == "svc":
            return SVC(probability=True, kernel="rbf", random_state=random_state)
        if algorithm == "knn":
            return KNeighborsClassifier(n_neighbors=7)
        if algorithm == "xgboost" and XGBClassifier is not None:
            return XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=random_state,
            )
        if algorithm == "lightgbm" and LGBMClassifier is not None:
            return LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                random_state=random_state,
            )
        return RandomForestClassifier(n_estimators=200, random_state=random_state)

    def train(
        self,
        df: pd.DataFrame,
        target_column: str,
        algorithm: AlgorithmName = "random_forest",
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> TrainingResult:
        df = df.copy()
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        if algorithm in {"ann", "cnn", "lstm"}:
            X_features, y_series = self.extractor.build_feature_matrix(df, target_column=target_column)
            deep_result = self.deep_trainer.train(
                X=X_features,
                y=y_series,
                algorithm=algorithm,
                model_name=algorithm,
                test_size=test_size,
                random_state=random_state,
            )
            return TrainingResult(
                model_name=deep_result.model_name,
                algorithm=deep_result.algorithm,
                metrics=deep_result.metrics,
                feature_names=deep_result.feature_names,
                label_classes=deep_result.label_classes,
                artifacts=deep_result.artifacts,
            )

        X_features, y_series = self.extractor.build_feature_matrix(df, target_column=target_column)
        if y_series is None:
            raise ValueError("Target series not available")

        encoder = LabelEncoder()
        y_encoded = encoder.fit_transform(y_series.astype(str))
        if len(encoder.classes_) < 2:
            raise ValueError("Training requires at least two classes")

        class_counts = np.bincount(y_encoded)
        can_stratify = len(np.unique(y_encoded)) > 1 and class_counts.min() >= 2 and len(y_encoded) * test_size >= len(np.unique(y_encoded))
        X_train, X_test, y_train, y_test = train_test_split(
            X_features,
            y_encoded,
            test_size=test_size,
            random_state=random_state,
            stratify=y_encoded if can_stratify else None,
        )

        estimator = self._build_estimator(algorithm, random_state)
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )

        param_grid = self._param_grid(algorithm)
        if param_grid and class_counts.min() >= 2:
            n_splits = max(2, min(5, int(class_counts.min())))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            search = RandomizedSearchCV(
                pipeline,
                param_distributions=param_grid,
                n_iter=min(10, sum(len(v) if isinstance(v, list) else 1 for v in param_grid.values())),
                scoring="f1_macro",
                n_jobs=-1,
                cv=cv,
                random_state=random_state,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_model = search.best_estimator_
        else:
            pipeline.fit(X_train, y_train)
            best_model = pipeline

        predictions = best_model.predict(X_test)
        proba = best_model.predict_proba(X_test) if hasattr(best_model, "predict_proba") else None

        metrics = self._compute_metrics(y_test, predictions, proba, encoder.classes_)
        model_name = algorithm
        model_dir = settings.model_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_model, model_dir / "model.joblib")
        joblib.dump(encoder, model_dir / "label_encoder.joblib")
        (model_dir / "features.json").write_text(json.dumps(list(X_features.columns), indent=2), encoding="utf-8")
        (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

        return TrainingResult(
            model_name=model_name,
            algorithm=algorithm,
            metrics=metrics,
            feature_names=list(X_features.columns),
            label_classes=list(encoder.classes_),
            artifacts={
                "model_path": str(model_dir / "model.joblib"),
                "label_encoder_path": str(model_dir / "label_encoder.joblib"),
                "metrics_path": str(model_dir / "metrics.json"),
            },
        )

    def _param_grid(self, algorithm: AlgorithmName) -> dict[str, list[Any]]:
        if algorithm == "random_forest":
            return {"model__n_estimators": [100, 200, 300], "model__max_depth": [None, 8, 16]}
        if algorithm == "svc":
            return {"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", "auto"]}
        if algorithm == "gradient_boosting":
            return {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1]}
        if algorithm == "knn":
            return {"model__n_neighbors": [3, 5, 7, 9], "model__weights": ["uniform", "distance"]}
        if algorithm in {"xgboost", "lightgbm"}:
            return {"model__n_estimators": [150, 250], "model__learning_rate": [0.03, 0.05]}
        return {}

    def _compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None, classes: np.ndarray) -> dict[str, Any]:
        report = classification_report(y_true, y_pred, target_names=[str(c) for c in classes], output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, y_pred)
        specificity = self._specificity(cm)
        sensitivity = float(np.mean(np.diag(cm) / (cm.sum(axis=1) + 1e-9))) if cm.size else 0.0
        roc_auc = None
        if y_proba is not None and len(classes) > 1:
            try:
                roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
            except Exception:
                roc_auc = None
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "specificity": float(specificity),
            "sensitivity": float(sensitivity),
            "roc_auc": roc_auc,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }

    def _specificity(self, cm: np.ndarray) -> float:
        if cm.size == 0:
            return 0.0
        scores = []
        total = cm.sum()
        for i in range(len(cm)):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = total - tp - fn - fp
            scores.append(tn / (tn + fp + 1e-9))
        return float(np.mean(scores))
