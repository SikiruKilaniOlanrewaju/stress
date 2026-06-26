import pandas as pd

from src.feature_engineering.extractor import FeatureExtractor


def test_extract_from_series() -> None:
    extractor = FeatureExtractor()
    result = extractor.extract_from_series(pd.Series([1, 2, 3, 4]), "hr")
    assert "hr_mean" in result
    assert "hr_rms" in result

