import pandas as pd

from src.training.trainer import ModelTrainer


def test_train_model() -> None:
    df = pd.DataFrame(
        {
            "hr": [72, 75, 80, 90, 68, 77, 85, 95],
            "eda": [0.12, 0.15, 0.18, 0.3, 0.1, 0.14, 0.2, 0.28],
            "eeg": [1.0, 1.1, 1.2, 1.5, 0.9, 1.05, 1.3, 1.55],
            "emg": [0.2, 0.22, 0.25, 0.35, 0.18, 0.21, 0.3, 0.4],
            "label": ["Low", "Low", "Moderate", "High", "Low", "Moderate", "High", "High"],
        }
    )
    trainer = ModelTrainer()
    result = trainer.train(df, target_column="label", algorithm="random_forest")
    assert result.model_name == "random_forest"
    assert "accuracy" in result.metrics
