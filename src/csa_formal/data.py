from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff


@dataclass(frozen=True)
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray | None
    market: str


def _duplicate_groups(X: pd.DataFrame) -> np.ndarray:
    hashes = pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)
    _, groups = np.unique(hashes, return_inverse=True)
    return groups.astype(np.int64)


def load_polish(path: str | Path) -> Dataset:
    path = Path(path)
    values, _ = arff.loadarff(path)
    frame = pd.DataFrame(values)
    X = frame.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    target = frame.iloc[:, -1]
    if target.dtype == object:
        target = target.str.decode("utf-8")
    y = pd.to_numeric(target).to_numpy(dtype=np.int64)
    X.columns = [f"X{i}" for i in range(1, X.shape[1] + 1)]
    if X.shape[1] != 64:
        raise ValueError(f"Polish files must contain 64 predictors, found {X.shape[1]}")
    return Dataset(path.stem, X, y, _duplicate_groups(X), "Polish")


def load_taiwan(path: str | Path) -> Dataset:
    frame = pd.read_csv(path)
    frame.columns = [str(c).strip() for c in frame.columns]
    target_name = "Bankrupt?"
    if target_name not in frame.columns:
        raise ValueError(f"Missing target column {target_name!r}")
    y = pd.to_numeric(frame.pop(target_name)).to_numpy(dtype=np.int64)
    X = frame.apply(pd.to_numeric, errors="coerce")
    # Constant removal is deliberately deferred to each training fold.
    return Dataset("taiwan", X, y, None, "Taiwan")


def load_named_dataset(raw_root: str | Path, name: str) -> Dataset:
    root = Path(raw_root)
    if name == "taiwan":
        return load_taiwan(root / "taiwan" / "data.csv")
    if name in {"1year", "2year", "3year", "4year", "5year"}:
        return load_polish(root / "polish" / f"{name}.arff")
    raise KeyError(name)
