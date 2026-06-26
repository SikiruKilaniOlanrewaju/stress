from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path = Path(__file__).resolve().parents[1]
    dataset_dir: Path = project_root / "dataset"
    raw_dir: Path = project_root / "dataset" / "raw"
    processed_dir: Path = project_root / "dataset" / "processed"
    model_dir: Path = project_root / "models" / "trained_models"
    db_path: Path = project_root / "stress_detection.db"
    max_upload_mb: int = 25

    def ensure_dirs(self) -> None:
        for path in [self.dataset_dir, self.raw_dir, self.processed_dir, self.model_dir]:
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
