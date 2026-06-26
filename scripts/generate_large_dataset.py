from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_large_stress_dataset(rows: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2024-01-01", periods=rows, freq="min")
    subjects = rng.integers(1, 41, size=rows)

    stress_levels = rng.choice(["Low Stress", "Moderate Stress", "High Stress"], size=rows, p=[0.45, 0.32, 0.23])
    label_map = {"Low Stress": 0, "Moderate Stress": 1, "High Stress": 2}
    label_id = np.vectorize(label_map.get)(stress_levels)

    hr = rng.normal(72 + label_id * 10, 6, size=rows).clip(45, 140)
    eda = rng.normal(0.12 + label_id * 0.14, 0.03, size=rows).clip(0.01, 1.5)
    eeg_alpha = rng.normal(1.3 - label_id * 0.18, 0.12, size=rows).clip(0.2, 3.0)
    eeg_beta = rng.normal(0.9 + label_id * 0.22, 0.11, size=rows).clip(0.1, 3.0)
    eeg_theta = rng.normal(1.0 + label_id * 0.08, 0.1, size=rows).clip(0.1, 3.0)
    eeg_delta = rng.normal(0.8 + label_id * 0.12, 0.09, size=rows).clip(0.1, 2.5)
    emg = rng.normal(0.18 + label_id * 0.11, 0.04, size=rows).clip(0.01, 1.2)
    skin_conductance = rng.normal(1.1 + label_id * 0.35, 0.2, size=rows).clip(0.1, 4.0)
    hrv = rng.normal(58 - label_id * 8, 7, size=rows).clip(10, 120)

    df = pd.DataFrame(
        {
            "timestamp": timestamps.astype(str),
            "subject_id": subjects,
            "heart_rate": hr.round(2),
            "eda": eda.round(4),
            "eeg_alpha": eeg_alpha.round(4),
            "eeg_beta": eeg_beta.round(4),
            "eeg_theta": eeg_theta.round(4),
            "eeg_delta": eeg_delta.round(4),
            "emg": emg.round(4),
            "skin_conductance": skin_conductance.round(4),
            "hrv": hrv.round(2),
            "label": stress_levels,
        }
    )

    outliers = rng.choice(df.index, size=max(1, rows // 50), replace=False)
    df.loc[outliers, "heart_rate"] *= rng.uniform(1.15, 1.5, size=len(outliers))
    df.loc[outliers, "eda"] *= rng.uniform(1.1, 1.7, size=len(outliers))
    df.loc[outliers, "emg"] *= rng.uniform(1.1, 1.6, size=len(outliers))

    missing_idx = rng.choice(df.index, size=max(1, rows // 80), replace=False)
    df.loc[missing_idx, "eda"] = np.nan

    duplicate_rows = df.sample(frac=0.02, random_state=seed)
    df = pd.concat([df, duplicate_rows], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output = project_root / "dataset" / "raw" / "large_synthetic_stress_dataset.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_large_stress_dataset()
    df.to_csv(output, index=False)
    print(f"Saved {len(df):,} rows to {output}")


if __name__ == "__main__":
    main()
