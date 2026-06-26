from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.config import settings
from src.database import db
from src.explainability.explainer import ModelExplainer
from src.prediction.predictor import PredictionService
from src.preprocessing.preprocessor import BiosignalPreprocessor
from src.training.trainer import ModelTrainer
from src.utils.validation import (
    allowed_extension,
    ensure_file_size,
    load_tabular_file,
    validate_prediction_payload,
)

router = APIRouter()

_preprocessor = BiosignalPreprocessor()
_trainer = ModelTrainer()


class PredictRequest(BaseModel):
    model_name: str = Field(default="random_forest")
    records: list[dict[str, Any]]


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/upload_dataset")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    if not allowed_extension(file.filename, {"csv", "xlsx", "xls", "json"}):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    content = await file.read()
    ensure_file_size(content, settings.max_upload_mb)
    df = load_tabular_file(file.filename, content)
    df = _preprocessor.clean_dataframe(df)
    preview = df.head(10).to_dict(orient="records")
    db.save_dataset_metadata(file.filename, df.shape[0], df.shape[1])
    return {
        "filename": file.filename,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": df.isna().sum().to_dict(),
        "preview": preview,
    }


@router.post("/train_model")
async def train_model(
    file: UploadFile = File(...),
    target_column: str = Form("label"),
    algorithm: str = Form("random_forest"),
    test_size: float = Form(0.2),
    random_state: int = Form(42),
) -> dict[str, Any]:
    if not allowed_extension(file.filename, {"csv", "xlsx", "xls", "json"}):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    content = await file.read()
    ensure_file_size(content, settings.max_upload_mb)
    df = load_tabular_file(file.filename, content)
    if target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{target_column}' not found")

    result = _trainer.train(
        df=df,
        target_column=target_column,
        algorithm=algorithm,  # type: ignore[arg-type]
        test_size=test_size,
        random_state=random_state,
    )
    db.save_training_run(result)
    return result.as_dict()


@router.post("/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    validate_prediction_payload(request.records)
    service = PredictionService()
    result = service.predict_records(request.model_name, request.records)
    return result


@router.get("/metrics/{model_name}")
def metrics(model_name: str) -> dict[str, Any]:
    model_dir = settings.model_dir / model_name
    metrics_file = model_dir / "metrics.json"
    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail="Metrics not found")
    return json.loads(metrics_file.read_text(encoding="utf-8"))


@router.get("/feature_importance/{model_name}")
def feature_importance(model_name: str) -> dict[str, Any]:
    explainer = ModelExplainer()
    return explainer.feature_importance(model_name)
