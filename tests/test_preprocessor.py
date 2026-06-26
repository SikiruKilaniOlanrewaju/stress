import pandas as pd

from src.preprocessing.preprocessor import BiosignalPreprocessor


def test_clean_dataframe() -> None:
    df = pd.DataFrame({"hr": [70, 70, None, 2000], "eda": [0.1, None, 0.2, 0.3]})
    pre = BiosignalPreprocessor()
    cleaned = pre.clean_dataframe(df)
    assert cleaned.isna().sum().sum() == 0

