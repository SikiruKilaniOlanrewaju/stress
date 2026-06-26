from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import fft, signal, stats

logger = logging.getLogger(__name__)


@dataclass
class FeatureExtractor:
    sample_rate: float = 128.0

    def extract_from_series(self, series: pd.Series, prefix: str) -> dict[str, float]:
        values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            return self._empty_features(prefix)

        freq, psd = signal.welch(values, fs=self.sample_rate, nperseg=min(256, len(values)))
        dominant_idx = int(np.argmax(psd)) if psd.size else 0
        freqs = np.fft.rfftfreq(len(values), d=1 / self.sample_rate)
        spectrum = np.abs(np.fft.rfft(values))

        return {
            f"{prefix}_mean": float(np.mean(values)),
            f"{prefix}_median": float(np.median(values)),
            f"{prefix}_std": float(np.std(values, ddof=0)),
            f"{prefix}_var": float(np.var(values, ddof=0)),
            f"{prefix}_rms": float(np.sqrt(np.mean(np.square(values)))),
            f"{prefix}_entropy": float(self._entropy(values)),
            f"{prefix}_kurtosis": float(stats.kurtosis(values, fisher=False, bias=False, nan_policy="omit")),
            f"{prefix}_skewness": float(stats.skew(values, bias=False, nan_policy="omit")),
            f"{prefix}_range": float(np.max(values) - np.min(values)),
            f"{prefix}_iqr": float(stats.iqr(values)),
            f"{prefix}_psd_mean": float(np.mean(psd)) if psd.size else 0.0,
            f"{prefix}_spectral_entropy": float(self._spectral_entropy(psd)),
            f"{prefix}_peak_frequency": float(freq[dominant_idx]) if psd.size else 0.0,
            f"{prefix}_fft_energy": float(np.sum(np.square(spectrum))),
            f"{prefix}_fft_peak": float(freqs[int(np.argmax(spectrum))]) if spectrum.size else 0.0,
        }

    def extract_row_features(self, row: pd.Series, numeric_columns: list[str]) -> dict[str, float]:
        values = pd.to_numeric(row[numeric_columns], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            return {f"row_{suffix}": 0.0 for suffix in [
                "mean",
                "median",
                "std",
                "var",
                "rms",
                "entropy",
                "kurtosis",
                "skewness",
                "range",
                "iqr",
                "min",
                "max",
                "sum",
                "energy",
            ]}

        return {
            "row_mean": float(np.mean(values)),
            "row_median": float(np.median(values)),
            "row_std": float(np.std(values, ddof=0)),
            "row_var": float(np.var(values, ddof=0)),
            "row_rms": float(np.sqrt(np.mean(np.square(values)))),
            "row_entropy": float(self._entropy(values)),
            "row_kurtosis": float(stats.kurtosis(values, fisher=False, bias=False, nan_policy="omit")),
            "row_skewness": float(stats.skew(values, bias=False, nan_policy="omit")),
            "row_range": float(np.max(values) - np.min(values)),
            "row_iqr": float(stats.iqr(values)),
            "row_min": float(np.min(values)),
            "row_max": float(np.max(values)),
            "row_sum": float(np.sum(values)),
            "row_energy": float(np.sum(np.square(values))),
        }

    def transform(self, df: pd.DataFrame, target_column: str | None = None) -> tuple[pd.DataFrame, pd.Series | None]:
        data = df.copy()
        target = data[target_column] if target_column and target_column in data.columns else None
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if target_column in numeric_cols:
            numeric_cols.remove(target_column)
        if not numeric_cols:
            raise ValueError("No numeric columns available for feature extraction")

        rows = []
        for _, row in data.iterrows():
            row_features = self.extract_row_features(row, numeric_cols)
            for column in numeric_cols:
                numeric_value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
                row_features[f"{column}_value"] = float(numeric_value) if pd.notna(numeric_value) else 0.0
            rows.append(row_features)
        feature_df = pd.DataFrame(rows).fillna(0.0)
        return feature_df, target

    def build_feature_matrix(self, df: pd.DataFrame, target_column: str | None = None) -> tuple[pd.DataFrame, pd.Series | None]:
        return self.transform(df, target_column=target_column)

    def _entropy(self, values: np.ndarray) -> float:
        hist, _ = np.histogram(values, bins=32, density=True)
        hist = hist[hist > 0]
        return float(-np.sum(hist * np.log2(hist + 1e-12)))

    def _spectral_entropy(self, psd: np.ndarray) -> float:
        if psd.size == 0:
            return 0.0
        psd = psd / (np.sum(psd) + 1e-12)
        psd = psd[psd > 0]
        return float(-np.sum(psd * np.log2(psd + 1e-12)))

    def _empty_features(self, prefix: str) -> dict[str, float]:
        return {f"{prefix}_{suffix}": 0.0 for suffix in [
            "mean",
            "median",
            "std",
            "var",
            "rms",
            "entropy",
            "kurtosis",
            "skewness",
            "range",
            "iqr",
            "psd_mean",
            "spectral_entropy",
            "peak_frequency",
            "fft_energy",
            "fft_peak",
        ]}
