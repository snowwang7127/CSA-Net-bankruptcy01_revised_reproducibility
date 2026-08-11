from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class FoldPreprocessor:
    columns: list[str]
    medians: np.ndarray
    scaler: StandardScaler
    add_missing_indicators: bool
    feature_names: list[str]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        raw = X.loc[:, self.columns].to_numpy(dtype=np.float64)
        missing = np.isnan(raw).astype(np.float32)
        filled = np.where(np.isnan(raw), self.medians[None, :], raw)
        values = self.scaler.transform(filled).astype(np.float32)
        if self.add_missing_indicators:
            return np.concatenate([values, missing], axis=1).astype(np.float32)
        return values


def fit_preprocessor(mode: str, X_train: pd.DataFrame) -> FoldPreprocessor:
    if mode not in {"polish_median_all_indicators_standard", "taiwan_median_standard"}:
        raise KeyError(mode)
    keep = X_train.nunique(dropna=True) > 1
    columns = X_train.columns[keep].tolist()
    if not columns:
        raise ValueError("No non-constant predictor remains in this training fold")
    raw = X_train.loc[:, columns].to_numpy(dtype=np.float64)
    medians = np.nanmedian(raw, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    filled = np.where(np.isnan(raw), medians[None, :], raw)
    scaler = StandardScaler().fit(filled)
    add_mask = mode.startswith("polish_")
    names = [f"value::{name}" for name in columns]
    if add_mask:
        names += [f"missing::{name}" for name in columns]
    return FoldPreprocessor(columns, medians, scaler, add_mask, names)
