from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
import yaml
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from .data import Dataset, load_named_dataset
from .estimators import build_classical, fit_torch, predict_torch
from .metrics import classification_metrics, select_f1_threshold
from .preprocessing import fit_preprocessor
from .search_spaces import TORCH_MODELS, candidates
from .torch_models import build_torch_model


def _jsonable(value: Any):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), indent=2, ensure_ascii=False), encoding="utf-8")


def read_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def system_info() -> dict:
    import lightgbm
    import scipy
    import shap
    import xgboost

    memory = psutil.virtual_memory()
    info = {
        "platform": platform.platform(),
        "os": platform.version(),
        "python": sys.version,
        "executable": sys.executable,
        "cpu": platform.processor(),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "ram_gib": round(memory.total / 1024**3, 2),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
        "shap": shap.__version__,
    }
    return info


def _predict_classical(model, X) -> np.ndarray:
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def _fit_platt(y: np.ndarray, probability: np.ndarray) -> LogisticRegression:
    z = logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(z, y)
    return model


def _apply_platt(model: LogisticRegression, probability: np.ndarray) -> np.ndarray:
    z = logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return model.predict_proba(z)[:, 1]


def _measure_inference(predict_fn, X: np.ndarray, repeats: int = 5) -> float:
    if len(X) == 0:
        return float("nan")
    reps = int(math.ceil(1000 / len(X)))
    sample = np.concatenate([X] * reps, axis=0)[:1000]
    predict_fn(sample)  # warm-up
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict_fn(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    return float(np.median(timings) * 1000)


def _save_artifact(
    path: Path,
    model_name: str,
    params: dict,
    preprocessor,
    model,
    feature_names: list[str],
    threshold: float,
    platt,
):
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path / "preprocessor.joblib")
    joblib.dump(platt, path / "platt.joblib")
    metadata = {
        "model_name": model_name,
        "params": params,
        "feature_names": feature_names,
        "threshold": threshold,
    }
    if model_name in TORCH_MODELS:
        torch.save(model.state_dict(), path / "model_state.pt")
    else:
        joblib.dump(model, path / "model.joblib")
    write_json(path / "metadata.json", metadata)


def make_outer_splits(dataset: Dataset, n_splits: int, seed: int):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(dataset.X, dataset.y, dataset.groups))


def write_split_manifest(dataset: Dataset, splits, path: Path) -> None:
    fold = np.full(len(dataset.y), -1, dtype=int)
    for i, (_, test_idx) in enumerate(splits):
        fold[test_idx] = i
    frame = pd.DataFrame(
        {
            "sample_index": np.arange(len(dataset.y)),
            "label": dataset.y,
            "duplicate_group": dataset.groups,
            "outer_fold": fold,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def run_model_fold(
    *,
    dataset: Dataset,
    model_name: str,
    outer_fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    config: dict,
    run_dir: Path,
    candidate_limit: int | None = None,
    max_epochs_override: int | None = None,
    inner_folds_override: int | None = None,
) -> dict:
    exp = config["experiment"]
    seed = int(exp["seed"] + outer_fold * 1000)
    result_path = run_dir / dataset.name / model_name / f"fold_{outer_fold}" / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    X_outer = dataset.X.iloc[train_idx]
    y_outer = dataset.y[train_idx]
    groups_outer = dataset.groups[train_idx]
    X_test_raw = dataset.X.iloc[test_idx]
    y_test = dataset.y[test_idx]
    preprocess_mode = (
        config["data"]["taiwan_preprocessing"]
        if dataset.name == "taiwan"
        else config["data"]["polish_preprocessing"]
    )
    n_inner = int(inner_folds_override or exp["inner_folds"])
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + 17)
    inner_splits = list(inner.split(X_outer, y_outer, groups_outer))
    candidate_list = candidates(model_name)[: candidate_limit or int(exp["tuning_candidates"])]
    history = []
    tuning_started = time.perf_counter()
    best = None
    for candidate_id, params in enumerate(candidate_list):
        oof = np.full(len(train_idx), np.nan, dtype=float)
        fold_scores, best_epochs = [], []
        fit_seconds = 0.0
        for inner_fold, (fit_rel, val_rel) in enumerate(inner_splits):
            prep = fit_preprocessor(preprocess_mode, X_outer.iloc[fit_rel])
            X_fit = prep.transform(X_outer.iloc[fit_rel])
            X_val = prep.transform(X_outer.iloc[val_rel])
            y_fit, y_val = y_outer[fit_rel], y_outer[val_rel]
            fold_seed = seed + candidate_id * 100 + inner_fold
            if model_name in TORCH_MODELS:
                fitted = fit_torch(
                    model_name,
                    params,
                    X_fit,
                    y_fit,
                    X_val,
                    y_val,
                    seed=fold_seed,
                    device=exp["device"],
                    max_epochs=int(max_epochs_override or exp["max_epochs"]),
                    patience=int(exp["patience"]),
                    batch_size=int(exp["batch_size"]),
                )
                pred = predict_torch(fitted.model, X_val, exp["device"])
                best_epochs.append(fitted.best_epoch)
                fit_seconds += fitted.elapsed_seconds
            else:
                started = time.perf_counter()
                fitted = build_classical(model_name, params, y_fit, fold_seed)
                fitted.fit(X_fit, y_fit)
                fit_seconds += time.perf_counter() - started
                pred = _predict_classical(fitted, X_val)
            oof[val_rel] = pred
            fold_scores.append(float(average_precision_score(y_val, pred)))
        entry = {
            "candidate_id": candidate_id,
            "params": params,
            "fold_auc_pr": fold_scores,
            "mean_auc_pr": float(np.mean(fold_scores)),
            "best_epochs": best_epochs,
            "fit_seconds": fit_seconds,
        }
        history.append(entry)
        if best is None or entry["mean_auc_pr"] > best["mean_auc_pr"]:
            best = {**entry, "oof": oof.copy()}
    assert best is not None and np.isfinite(best["oof"]).all()
    tuning_seconds = time.perf_counter() - tuning_started
    threshold = select_f1_threshold(y_outer, best["oof"])
    platt = _fit_platt(y_outer, best["oof"])
    prep = fit_preprocessor(preprocess_mode, X_outer)
    X_train = prep.transform(X_outer)
    X_test = prep.transform(X_test_raw)
    final_started = time.perf_counter()
    parameter_count = None
    peak_gpu_mib = 0.0
    final_epochs = None
    if model_name in TORCH_MODELS:
        selected_epochs = best["best_epochs"] or [int(max_epochs_override or exp["max_epochs"])]
        final_epochs = max(1, int(round(float(np.median(selected_epochs)))))
        fitted_final = fit_torch(
            model_name,
            best["params"],
            X_train,
            y_outer,
            None,
            None,
            seed=seed + 999,
            device=exp["device"],
            batch_size=int(exp["batch_size"]),
            fixed_epochs=final_epochs,
        )
        model = fitted_final.model
        raw_probability = predict_torch(model, X_test, exp["device"])
        predict_fn = lambda values: predict_torch(model, values, exp["device"])
        parameter_count = fitted_final.parameter_count
        peak_gpu_mib = fitted_final.peak_gpu_mib
    else:
        model = build_classical(model_name, best["params"], y_outer, seed + 999)
        model.fit(X_train, y_outer)
        raw_probability = _predict_classical(model, X_test)
        predict_fn = lambda values: _predict_classical(model, values)
    final_train_seconds = time.perf_counter() - final_started
    calibrated_probability = _apply_platt(platt, raw_probability)
    raw_metrics = classification_metrics(y_test, raw_probability, threshold, int(exp["ece_bins"]))
    calibrated_threshold = select_f1_threshold(y_outer, _apply_platt(platt, best["oof"]))
    calibrated_metrics = classification_metrics(
        y_test, calibrated_probability, calibrated_threshold, int(exp["ece_bins"])
    )
    inference_ms = _measure_inference(predict_fn, X_test)
    fold_dir = result_path.parent
    fold_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "sample_index": test_idx,
            "label": y_test,
            "probability_raw": raw_probability,
            "probability_platt": calibrated_probability,
            "threshold_raw": threshold,
            "threshold_platt": calibrated_threshold,
        }
    ).to_csv(fold_dir / "predictions.csv", index=False)
    pd.DataFrame(
        {
            "sample_index": train_idx,
            "label": y_outer,
            "inner_oof_probability": best["oof"],
        }
    ).to_csv(fold_dir / "inner_oof_predictions.csv", index=False)
    _save_artifact(
        fold_dir / "artifact",
        model_name,
        best["params"],
        prep,
        model,
        prep.feature_names,
        threshold,
        platt,
    )
    result = {
        "dataset": dataset.name,
        "model": model_name,
        "outer_fold": outer_fold,
        "seed": seed,
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "preprocessing": preprocess_mode,
        "selected_candidate_id": best["candidate_id"],
        "selected_params": best["params"],
        "selected_inner_auc_pr": best["mean_auc_pr"],
        "final_epochs": final_epochs,
        "metrics_raw": raw_metrics,
        "metrics_platt": calibrated_metrics,
        "tuning_seconds": tuning_seconds,
        "final_train_seconds": final_train_seconds,
        "inference_ms_per_1000": inference_ms,
        "parameter_count": parameter_count,
        "peak_gpu_mib": peak_gpu_mib,
        "tuning_history": history,
    }
    write_json(result_path, result)
    return result


def run_nested(
    config_path: str | Path,
    dataset_names: list[str],
    model_names: list[str],
    run_dir: str | Path,
    *,
    outer_fold_limit: int | None = None,
    candidate_limit: int | None = None,
    max_epochs_override: int | None = None,
    inner_folds_override: int | None = None,
) -> list[dict]:
    config_path = Path(config_path).resolve()
    project_root = config_path.parent
    config = read_config(config_path)
    raw_root = project_root / "data" / "raw"
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "system_info.json", system_info())
    write_json(run_dir / "config_snapshot.json", config)
    results = []
    for dataset_name in dataset_names:
        dataset = load_named_dataset(raw_root, dataset_name)
        splits = make_outer_splits(dataset, int(config["experiment"]["outer_folds"]), int(config["experiment"]["seed"]))
        write_split_manifest(dataset, splits, run_dir / dataset.name / "outer_split_manifest.csv")
        dataset_summary = {
            "name": dataset.name,
            "samples": len(dataset.y),
            "features": dataset.X.shape[1],
            "positives": int(dataset.y.sum()),
            "positive_rate": float(dataset.y.mean()),
            "missing_values": int(dataset.X.isna().sum().sum()),
            "unique_duplicate_groups": int(np.unique(dataset.groups).size),
            "dropped_features": dataset.dropped_features,
        }
        write_json(run_dir / dataset.name / "dataset_summary.json", dataset_summary)
        selected_splits = splits[:outer_fold_limit] if outer_fold_limit else splits
        for outer_fold, (train_idx, test_idx) in enumerate(selected_splits):
            for model_name in model_names:
                result = run_model_fold(
                    dataset=dataset,
                    model_name=model_name,
                    outer_fold=outer_fold,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    config=config,
                    run_dir=run_dir,
                    candidate_limit=candidate_limit,
                    max_epochs_override=max_epochs_override,
                    inner_folds_override=inner_folds_override,
                )
                results.append(result)
                print(
                    f"DONE dataset={dataset.name} fold={outer_fold} model={model_name} "
                    f"auc_pr={result['metrics_raw']['auc_pr']:.4f} auc_roc={result['metrics_raw']['auc_roc']:.4f}",
                    flush=True,
                )
    write_json(run_dir / "completed_results.json", results)
    return results

