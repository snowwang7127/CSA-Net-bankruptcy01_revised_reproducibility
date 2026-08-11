from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import load_artifact
from .data import load_named_dataset
from .metrics import classification_metrics


NOISE_LEVELS = (0.05, 0.10, 0.20)
MISSING_LEVELS = (0.05, 0.10, 0.20)
REPORT_METRICS = ("auc_roc", "auc_pr", "f1", "recall", "g_mean", "brier", "ece")


def _seed(base: int, dataset: str, fold: int, condition: str) -> int:
    return int((base + fold * 1009 + zlib.crc32(f"{dataset}:{condition}".encode())) % (2**32 - 1))


def perturb_noise(X_test: pd.DataFrame, X_train: pd.DataFrame, sigma: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = X_test.to_numpy(dtype=float, copy=True)
    observed = np.isfinite(values)
    scale = np.nanstd(X_train.to_numpy(dtype=float), axis=0, ddof=0)
    scale[~np.isfinite(scale)] = 0.0
    noise = rng.normal(size=values.shape) * (sigma * scale.reshape(1, -1))
    values[observed] += noise[observed]
    return pd.DataFrame(values, columns=X_test.columns, index=X_test.index)


def perturb_missing(X_test: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = X_test.to_numpy(dtype=float, copy=True)
    observed_positions = np.argwhere(np.isfinite(values))
    count = int(round(rate * len(observed_positions)))
    chosen = rng.choice(len(observed_positions), size=count, replace=False)
    coordinates = observed_positions[chosen]
    values[coordinates[:, 0], coordinates[:, 1]] = np.nan
    return pd.DataFrame(values, columns=X_test.columns, index=X_test.index)


def run_robustness(run_dir: str | Path, raw_root: str | Path, device: str = "cuda", seed: int = 20260810):
    run_dir, raw_root = Path(run_dir), Path(raw_root)
    output_root = run_dir / "robustness"
    rows = []
    for dataset_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "outer_split_manifest.csv").exists()):
        dataset = load_named_dataset(raw_root, dataset_dir.name)
        manifest = pd.read_csv(dataset_dir / "outer_split_manifest.csv")
        for fold in sorted(manifest["outer_fold"].unique()):
            test_idx = manifest.loc[manifest.outer_fold == fold, "sample_index"].to_numpy(int)
            train_idx = manifest.loc[manifest.outer_fold != fold, "sample_index"].to_numpy(int)
            X_test = dataset.X.iloc[test_idx]
            X_train = dataset.X.iloc[train_idx]
            conditions: dict[str, pd.DataFrame] = {"clean": X_test}
            for level in NOISE_LEVELS:
                name = f"noise_{level:.2f}"
                conditions[name] = perturb_noise(X_test, X_train, level, _seed(seed, dataset.name, int(fold), name))
            for level in MISSING_LEVELS:
                name = f"missing_{level:.2f}"
                conditions[name] = perturb_missing(X_test, level, _seed(seed, dataset.name, int(fold), name))
            for model_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
                fold_dir = model_dir / f"fold_{fold}"
                artifact = fold_dir / "artifact"
                if not artifact.exists():
                    continue
                checkpoint = output_root / dataset.name / model_dir.name / f"fold_{fold}.json"
                if checkpoint.exists():
                    model_rows = json.loads(checkpoint.read_text(encoding="utf-8"))
                    rows.extend(model_rows)
                    continue
                metadata, preprocessor, _, _, predict = load_artifact(artifact, device)
                y_test = dataset.y[test_idx]
                condition_metrics = {}
                for condition, raw in conditions.items():
                    transformed = preprocessor.transform(raw)
                    probability = np.asarray(predict(transformed), dtype=float)
                    condition_metrics[condition] = classification_metrics(
                        y_test, probability, float(metadata["threshold"]), 10
                    )
                clean = condition_metrics["clean"]
                model_rows = []
                for condition, values in condition_metrics.items():
                    for metric in REPORT_METRICS:
                        direction = -1.0 if metric in {"brier", "ece"} else 1.0
                        delta = direction * (values[metric] - clean[metric])
                        retention = values[metric] / clean[metric] if clean[metric] != 0 else np.nan
                        model_rows.append(
                            {
                                "dataset": dataset.name,
                                "model": model_dir.name,
                                "outer_fold": int(fold),
                                "condition": condition,
                                "metric": metric,
                                "clean": clean[metric],
                                "perturbed": values[metric],
                                "delta_signed_better_positive": delta,
                                "retention": retention,
                            }
                        )
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_text(json.dumps(model_rows, indent=2), encoding="utf-8")
                rows.extend(model_rows)
    frame = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / "robustness_fold_metrics.csv", index=False)
    if not frame.empty:
        summary = (
            frame.groupby(["dataset", "model", "condition", "metric"])
            .agg(
                clean_mean=("clean", "mean"),
                perturbed_mean=("perturbed", "mean"),
                delta_mean=("delta_signed_better_positive", "mean"),
                delta_std=("delta_signed_better_positive", "std"),
                retention_mean=("retention", "mean"),
            )
            .reset_index()
        )
        summary.to_csv(output_root / "robustness_summary.csv", index=False)
    return frame

