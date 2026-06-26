from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

import pandas as pd
from fastapi import HTTPException


def allowed_extension(filename: str | None, allowed: set[str]) -> bool:
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[-1].lower()
    return ext in allowed


def ensure_file_size(content: bytes, max_mb: int) -> None:
    if len(content) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large")


def load_tabular_file(filename: str, content: bytes) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    buffer = io.BytesIO(content)
    if suffix == ".csv":
        return pd.read_csv(buffer)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(buffer)
    if suffix == ".json":
        return pd.read_json(buffer)
    raise HTTPException(status_code=400, detail="Unsupported file type")


def validate_prediction_payload(records: Iterable[dict]) -> None:
    records = list(records)
    if not records:
        raise HTTPException(status_code=400, detail="At least one record is required")
    if not all(isinstance(row, dict) for row in records):
        raise HTTPException(status_code=400, detail="Prediction records must be objects")
