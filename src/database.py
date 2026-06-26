from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import settings

Base = declarative_base()
engine = create_engine(f"sqlite:///{settings.db_path}", future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class DatasetRecord(Base):
    __tablename__ = "dataset_records"

    id = Column(Integer, primary_key=True)
    filename = Column(String(255), nullable=False)
    rows = Column(Integer, nullable=False)
    columns = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True)
    model_name = Column(String(255), nullable=False)
    algorithm = Column(String(100), nullable=False)
    metrics_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


Base.metadata.create_all(bind=engine)


class DatabaseService:
    def save_dataset_metadata(self, filename: str, rows: int, columns: int) -> None:
        with SessionLocal() as session:
            session.add(DatasetRecord(filename=filename, rows=rows, columns=columns))
            session.commit()

    def save_training_run(self, result: Any) -> None:
        with SessionLocal() as session:
            session.add(
                TrainingRun(
                    model_name=result.model_name,
                    algorithm=result.algorithm,
                    metrics_json=json.dumps(result.metrics, default=float),
                )
            )
            session.commit()


db = DatabaseService()
