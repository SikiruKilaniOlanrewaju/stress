from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)


ScalerName = Literal["standard", "minmax", "robust"]


@dataclass
class BiosignalPreprocessor:
    low_cutoff: float = 0.5
    high_cutoff: float = 45.0
    sampling_rate: float = 128.0
    filter_order: int = 4

    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.drop_duplicates()
        df = df.replace([np.inf, -np.inf], np.nan)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy="median")
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            df[numeric_cols] = self.remove_outliers_iqr(df[numeric_cols])
        return df.ffill().bfill().fillna(0)

    def remove_outliers_iqr(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        for column in cleaned.columns:
            q1 = cleaned[column].quantile(0.25)
            q3 = cleaned[column].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            cleaned[column] = cleaned[column].clip(lower, upper)
        return cleaned

    def remove_outliers_zscore(self, df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
        cleaned = df.copy()
        for column in cleaned.columns:
            z = (cleaned[column] - cleaned[column].mean()) / (cleaned[column].std(ddof=0) + 1e-9)
            cleaned[column] = cleaned[column].where(z.abs() < threshold, cleaned[column].median())
        return cleaned

    def butterworth_filter(self, data: np.ndarray, mode: Literal["lowpass", "highpass", "bandpass"] = "bandpass") -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        if mode == "lowpass":
            normal_cutoff = self.high_cutoff / nyquist
            b, a = signal.butter(self.filter_order, normal_cutoff, btype="low", analog=False)
        elif mode == "highpass":
            normal_cutoff = self.low_cutoff / nyquist
            b, a = signal.butter(self.filter_order, normal_cutoff, btype="high", analog=False)
        else:
            low = self.low_cutoff / nyquist
            high = self.high_cutoff / nyquist
            b, a = signal.butter(self.filter_order, [low, high], btype="band")
        return signal.filtfilt(b, a, data)

    def normalize(self, df: pd.DataFrame, method: ScalerName = "standard") -> pd.DataFrame:
        scaler = {
            "standard": StandardScaler(),
            "minmax": MinMaxScaler(),
            "robust": RobustScaler(),
        }[method]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df.copy()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        return df

    def preprocess_signal_array(self, data: np.ndarray, filter_mode: str = "bandpass") -> np.ndarray:
        filtered = self.butterworth_filter(data, mode=filter_mode) if data.size > 8 else data
        return (filtered - np.mean(filtered)) / (np.std(filtered) + 1e-9)
