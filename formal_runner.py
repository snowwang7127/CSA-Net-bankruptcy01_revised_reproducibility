from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import logging
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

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

from .data import Dataset, load_named_dataset
from .estimators import build_classical, fit_torch, predict_torch
from .hybrid import crossfit_tree_prior, fit_hybrid, predict_hybrid, split_indices
from .metrics import classification_metrics, select_f1_threshold
from .preprocessing import fit_preprocessor
from .search_spaces import TORCH_MODELS, candidates


LOGGER = logging.getLogger("csa_formal")


def jsonable(value: Any):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, Path): return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False), encoding="utf-8")


def read_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def system_info() -> dict:
    import lightgbm, scipy, shap, xgboost
    packages = {}
    for name in ["pytorch-tabnet", "rtdl-revisiting-models", "imbalanced-learn", "pandas", "numpy"]:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(), "python": sys.version, "executable": sys.executable,
        "cpu": platform.processor(), "logical_cpu_count": psutil.cpu_count(True),
        "physical_cpu_count": psutil.cpu_count(False), "ram_gib": round(memory.total / 1024**3, 2),
        "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "sklearn": sklearn.__version__, "scipy": scipy.__version__, "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__, "shap": shap.__version__, "packages": packages,
    }


def _fit_platt(y: np.ndarray, probability: np.ndarray) -> LogisticRegression:
    z = logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(z, y)
    return model


def _apply_platt(model: LogisticRegression, probability: np.ndarray) -> np.ndarray:
    z = logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return model.predict_proba(z)[:, 1]


def _peak_working_set_mib() -> float:
    info = psutil.Process().memory_info()
    return float(getattr(info, "peak_wset", info.rss) / 1024**2)


def _measure_inference(predict_raw: Callable[[pd.DataFrame], np.ndarray], X_raw: pd.DataFrame, repeats: int = 5) -> float:
    reps = int(math.ceil(1000 / len(X_raw)))
    sample = pd.concat([X_raw] * reps, ignore_index=True).iloc[:1000]
    predict_raw(sample)
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        predict_raw(sample)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        timings.append(time.perf_counter() - started)
    return float(np.median(timings) * 1000)


def preprocess_mode(dataset: Dataset) -> str:
    return "polish_median_all_indicators_standard" if dataset.market == "Polish" else "taiwan_median_standard"


def model_batch_size(exp: dict, name: str) -> int:
    return int(exp.get("batch_size_by_model", {}).get(name, exp["batch_size"]))


def outer_splits(dataset: Dataset, n_splits: int, seed: int):
    return split_indices(dataset.y, dataset.groups, n_splits, seed)


def write_split_manifest(dataset: Dataset, splits, path: Path, seed: int) -> None:
    fold_assignment = np.full(len(dataset.y), -1, dtype=int)
    overlaps = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        fold_assignment[test_idx] = fold
        overlap = 0 if dataset.groups is None else len(set(dataset.groups[train_idx]) & set(dataset.groups[test_idx]))
        overlaps.append(overlap)
    frame = pd.DataFrame({"sample_index": np.arange(len(dataset.y)), "label": dataset.y,
                          "outer_fold": fold_assignment})
    if dataset.groups is not None: frame["duplicate_group"] = dataset.groups
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    write_json(path.with_suffix(".json"), {"seed": seed, "n_splits": len(splits),
                                           "duplicate_group_overlap_by_fold": overlaps})


def _save_standard_artifact(path: Path, name: str, params: dict, prep, model, threshold: float, platt) -> None:
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(prep, path / "preprocessor.joblib")
    joblib.dump(platt, path / "platt.joblib")
    if name in TORCH_MODELS: torch.save(model.state_dict(), path / "model_state.pt")
    else: joblib.dump(model, path / "model.joblib")
    write_json(path / "metadata.json", {"model": name, "params": params,
                                         "feature_names": prep.feature_names, "threshold": threshold})


def run_standard_fold(dataset: Dataset, name: str, outer_fold: int, train_idx: np.ndarray, test_idx: np.ndarray,
                      config: dict, run_dir: Path, candidate_limit: int | None = None) -> dict:
    result_path = run_dir / dataset.name / name / f"fold_{outer_fold}" / "result.json"
    if result_path.exists(): return json.loads(result_path.read_text(encoding="utf-8"))
    exp = config["experiment"]
    seed = int(exp["seed"] + outer_fold * 1000)
    X_outer, y_outer = dataset.X.iloc[train_idx], dataset.y[train_idx]
    groups_outer = None if dataset.groups is None else dataset.groups[train_idx]
    X_test, y_test = dataset.X.iloc[test_idx], dataset.y[test_idx]
    mode = preprocess_mode(dataset)
    inner_splits = split_indices(y_outer, groups_outer, int(exp["inner_folds"]), seed + 17)
    batch_size = model_batch_size(exp, name)
    candidate_list = candidates(name)[: candidate_limit or int(exp["tuning_candidates"])]
    history, best = [], None
    tuning_started = time.perf_counter()
    for candidate_id, params in enumerate(candidate_list):
        oof = np.full(len(y_outer), np.nan, dtype=float)
        fold_scores, best_epochs, fit_seconds = [], [], 0.0
        for inner_fold, (fit_rel, val_rel) in enumerate(inner_splits):
            prep = fit_preprocessor(mode, X_outer.iloc[fit_rel])
            X_fit, X_val = prep.transform(X_outer.iloc[fit_rel]), prep.transform(X_outer.iloc[val_rel])
            y_fit, y_val = y_outer[fit_rel], y_outer[val_rel]
            fold_seed = seed + candidate_id * 100 + inner_fold
            if name in TORCH_MODELS:
                fitted = fit_torch(name, params, X_fit, y_fit, X_val, y_val, seed=fold_seed,
                                   device=exp["device"], max_epochs=int(exp["max_epochs"]),
                                   patience=int(exp["patience"]), batch_size=batch_size)
                pred = predict_torch(fitted.model, X_val, exp["device"], batch_size)
                best_epochs.append(fitted.best_epoch)
                fit_seconds += fitted.elapsed_seconds
            else:
                started = time.perf_counter()
                fitted = build_classical(name, params, y_fit, fold_seed)
                fitted.fit(X_fit, y_fit)
                fit_seconds += time.perf_counter() - started
                pred = fitted.predict_proba(X_val)[:, 1]
            oof[val_rel] = pred
            fold_scores.append(float(average_precision_score(y_val, pred)))
        entry = {"candidate_id": candidate_id, "params": params, "fold_auc_pr": fold_scores,
                 "mean_auc_pr": float(np.mean(fold_scores)), "best_epochs": best_epochs,
                 "fit_seconds": fit_seconds}
        history.append(entry)
        if best is None or entry["mean_auc_pr"] > best["mean_auc_pr"]:
            best = {**entry, "oof": oof.copy()}
    if best is None or not np.isfinite(best["oof"]).all(): raise RuntimeError("Invalid inner OOF predictions")
    tuning_seconds = time.perf_counter() - tuning_started
    threshold = select_f1_threshold(y_outer, best["oof"])
    platt = _fit_platt(y_outer, best["oof"])
    calibrated_threshold = select_f1_threshold(y_outer, _apply_platt(platt, best["oof"]))
    prep = fit_preprocessor(mode, X_outer)
    X_fit, X_eval = prep.transform(X_outer), prep.transform(X_test)
    final_started = time.perf_counter()
    final_epochs, parameter_count, peak_gpu = None, None, 0.0
    if name in TORCH_MODELS:
        final_epochs = max(1, int(round(float(np.median(best["best_epochs"])))))
        fitted = fit_torch(name, best["params"], X_fit, y_outer, None, None, seed=seed + 999,
                           device=exp["device"], batch_size=batch_size, fixed_epochs=final_epochs)
        model = fitted.model
        probability = predict_torch(model, X_eval, exp["device"])
        parameter_count, peak_gpu = fitted.parameter_count, fitted.peak_gpu_mib
        predict_raw = lambda raw: predict_torch(model, prep.transform(raw), exp["device"])
    else:
        model = build_classical(name, best["params"], y_outer, seed + 999)
        model.fit(X_fit, y_outer)
        probability = model.predict_proba(X_eval)[:, 1]
        predict_raw = lambda raw: model.predict_proba(prep.transform(raw))[:, 1]
    final_train_seconds = time.perf_counter() - final_started
    calibrated = _apply_platt(platt, probability)
    fold_dir = result_path.parent
    fold_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_index": test_idx, "label": y_test, "probability_raw": probability,
                  "probability_platt": calibrated, "threshold_raw": threshold,
                  "threshold_platt": calibrated_threshold}).to_csv(fold_dir / "predictions.csv", index=False)
    pd.DataFrame({"sample_index": train_idx, "label": y_outer,
                  "inner_oof_probability": best["oof"]}).to_csv(fold_dir / "inner_oof_predictions.csv", index=False)
    _save_standard_artifact(fold_dir / "artifact", name, best["params"], prep, model, threshold, platt)
    result = {
        "dataset": dataset.name, "model": name, "outer_fold": outer_fold, "seed": seed,
        "train_size": len(train_idx), "test_size": len(test_idx), "preprocessing": mode,
        "selected_candidate_id": best["candidate_id"], "selected_params": best["params"],
        "selected_inner_auc_pr": best["mean_auc_pr"], "final_epochs": final_epochs,
        "metrics_raw": classification_metrics(y_test, probability, threshold, int(exp["ece_bins"])),
        "metrics_platt": classification_metrics(y_test, calibrated, calibrated_threshold, int(exp["ece_bins"])),
        "tuning_seconds": tuning_seconds, "final_train_seconds": final_train_seconds,
        "inference_ms_per_1000": _measure_inference(predict_raw, X_test),
        "parameter_count": parameter_count, "peak_gpu_mib": peak_gpu,
        "process_peak_working_set_mib": _peak_working_set_mib(),
        "implementation": model.__class__.__module__ + "." + model.__class__.__name__,
        "tuning_history": history,
    }
    write_json(result_path, result)
    return result


def run_hybrid_fold(dataset: Dataset, outer_fold: int, train_idx: np.ndarray, test_idx: np.ndarray,
                    config: dict, run_dir: Path, candidate_limit: int | None = None) -> dict:
    name = "revised_csa_net"
    result_path = run_dir / dataset.name / name / f"fold_{outer_fold}" / "result.json"
    if result_path.exists(): return json.loads(result_path.read_text(encoding="utf-8"))
    exp = config["experiment"]
    seed = int(exp["seed"] + outer_fold * 1000)
    X_outer, y_outer = dataset.X.iloc[train_idx], dataset.y[train_idx]
    groups_outer = None if dataset.groups is None else dataset.groups[train_idx]
    X_test, y_test = dataset.X.iloc[test_idx], dataset.y[test_idx]
    mode = preprocess_mode(dataset)
    batch_size = model_batch_size(exp, name)
    lgbm_result_path = run_dir / dataset.name / "lightgbm" / f"fold_{outer_fold}" / "result.json"
    if not lgbm_result_path.exists(): raise RuntimeError("LightGBM must finish before revised CSA-Net")
    lgbm_result = json.loads(lgbm_result_path.read_text(encoding="utf-8"))
    tree_params = lgbm_result["selected_params"]
    inner_splits = split_indices(y_outer, groups_outer, int(exp["inner_folds"]), seed + 17)
    prior_started = time.perf_counter()
    inner_priors = []
    for inner_fold, (fit_rel, val_rel) in enumerate(inner_splits):
        prior = crossfit_tree_prior(
            X_outer.iloc[fit_rel], y_outer[fit_rel],
            None if groups_outer is None else groups_outer[fit_rel], X_outer.iloc[val_rel], mode,
            tree_params, seed + 20000 + inner_fold * 1000, int(exp["inner_folds"]),
        )
        inner_priors.append((fit_rel, val_rel, prior))
    prior_cache_seconds = time.perf_counter() - prior_started
    history, best = [], None
    candidate_list = candidates(name)[: candidate_limit or int(exp["tuning_candidates"])]
    tuning_started = time.perf_counter()
    for candidate_id, params in enumerate(candidate_list):
        oof = np.full(len(y_outer), np.nan, dtype=float)
        fold_scores, best_epochs, fit_seconds = [], [], 0.0
        for inner_fold, (fit_rel, val_rel, prior) in enumerate(inner_priors):
            fitted = fit_hybrid(
                params, prior.train_inputs, y_outer[fit_rel], prior.oof_logit,
                prior.eval_inputs, y_outer[val_rel], prior.eval_logit,
                seed=seed + candidate_id * 100 + inner_fold, max_epochs=int(exp["max_epochs"]),
                patience=int(exp["patience"]), batch_size=batch_size,
            )
            pred, _ = predict_hybrid(fitted.model, prior.eval_inputs, prior.eval_logit, batch_size)
            oof[val_rel] = pred
            fold_scores.append(float(average_precision_score(y_outer[val_rel], pred)))
            best_epochs.append(fitted.best_epoch)
            fit_seconds += fitted.elapsed_seconds
        entry = {"candidate_id": candidate_id, "params": params, "fold_auc_pr": fold_scores,
                 "mean_auc_pr": float(np.mean(fold_scores)), "best_epochs": best_epochs,
                 "fit_seconds": fit_seconds}
        history.append(entry)
        if best is None or entry["mean_auc_pr"] > best["mean_auc_pr"]:
            best = {**entry, "oof": oof.copy()}
    tuning_seconds = prior_cache_seconds + time.perf_counter() - tuning_started
    threshold = select_f1_threshold(y_outer, best["oof"])
    platt = _fit_platt(y_outer, best["oof"])
    calibrated_threshold = select_f1_threshold(y_outer, _apply_platt(platt, best["oof"]))
    final_started = time.perf_counter()
    full_prior = crossfit_tree_prior(X_outer, y_outer, groups_outer, X_test, mode, tree_params,
                                     seed + 50000, int(exp["inner_folds"]))
    final_epochs = max(1, int(round(float(np.median(best["best_epochs"])))))
    fitted = fit_hybrid(best["params"], full_prior.train_inputs, y_outer, full_prior.oof_logit,
                        None, None, None, seed=seed + 999, max_epochs=int(exp["max_epochs"]),
                        patience=int(exp["patience"]), batch_size=batch_size, fixed_epochs=final_epochs)
    probability, amplitude = predict_hybrid(fitted.model, full_prior.eval_inputs, full_prior.eval_logit)
    final_train_seconds = time.perf_counter() - final_started
    calibrated = _apply_platt(platt, probability)
    fold_dir = result_path.parent
    artifact = fold_dir / "artifact"
    artifact.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_prior.preprocessor, artifact / "preprocessor.joblib")
    joblib.dump(full_prior.tree, artifact / "lightgbm_prior.joblib")
    joblib.dump(platt, artifact / "platt.joblib")
    torch.save(fitted.model.state_dict(), artifact / "model_state.pt")
    write_json(artifact / "metadata.json", {"model": name, "params": best["params"],
                                             "tree_params": tree_params,
                                             "feature_names": full_prior.preprocessor.feature_names,
                                             "threshold": threshold})
    pd.DataFrame({"sample_index": test_idx, "label": y_test,
                  "tree_probability": full_prior.eval_probability, "probability_raw": probability,
                  "probability_platt": calibrated, "adaptive_amplitude": amplitude,
                  "threshold_raw": threshold, "threshold_platt": calibrated_threshold}).to_csv(
        fold_dir / "predictions.csv", index=False)
    pd.DataFrame({"sample_index": train_idx, "label": y_outer,
                  "tree_oof_probability": full_prior.oof_probability,
                  "inner_oof_probability": best["oof"]}).to_csv(fold_dir / "inner_oof_predictions.csv", index=False)
    def predict_raw(raw: pd.DataFrame):
        transformed = full_prior.preprocessor.transform(raw)
        tree_p = full_prior.tree.predict_proba(transformed)[:, 1]
        p, _ = predict_hybrid(fitted.model, transformed,
                              np.log(np.clip(tree_p, 1e-6, 1-1e-6) / np.clip(1-tree_p, 1e-6, 1)))
        return p
    result = {
        "dataset": dataset.name, "model": name, "outer_fold": outer_fold, "seed": seed,
        "train_size": len(train_idx), "test_size": len(test_idx), "preprocessing": mode,
        "selected_candidate_id": best["candidate_id"], "selected_params": best["params"],
        "selected_tree_params": tree_params, "selected_inner_auc_pr": best["mean_auc_pr"],
        "final_epochs": final_epochs,
        "metrics_raw": classification_metrics(y_test, probability, threshold, int(exp["ece_bins"])),
        "metrics_platt": classification_metrics(y_test, calibrated, calibrated_threshold, int(exp["ece_bins"])),
        "tree_prior_metrics_raw_at_csa_threshold": classification_metrics(
            y_test, full_prior.eval_probability, threshold, int(exp["ece_bins"])),
        "tuning_seconds": tuning_seconds + float(lgbm_result["tuning_seconds"]),
        "csa_only_tuning_seconds": tuning_seconds, "prior_selection_seconds": lgbm_result["tuning_seconds"],
        "final_train_seconds": final_train_seconds,
        "inference_ms_per_1000": _measure_inference(predict_raw, X_test),
        "parameter_count": fitted.parameter_count, "peak_gpu_mib": fitted.peak_gpu_mib,
        "process_peak_working_set_mib": _peak_working_set_mib(),
        "amplitude_mean": float(amplitude.mean()), "amplitude_std": float(amplitude.std()),
        "tree_oof_self_fit_count": 0, "implementation": "LightGBM + ErrorAwareAdaptiveResidual",
        "inner_tree_prior_manifests": [p.fold_manifest for _, _, p in inner_priors],
        "final_tree_prior_manifest": full_prior.fold_manifest, "tuning_history": history,
    }
    write_json(result_path, result)
    return result


def run_nested(config_path: str | Path, run_dir: str | Path, dataset_names: list[str] | None = None,
               model_names: list[str] | None = None, outer_fold_limit: int | None = None,
               candidate_limit: int | None = None) -> list[dict]:
    config_path = Path(config_path).resolve()
    root = config_path.parent
    config = read_config(config_path)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "system_info.json", system_info())
    write_json(run_dir / "config_snapshot.json", config)
    all_models = config["models"]
    export_spaces = {name: candidates(name) for name in all_models}
    write_json(run_dir / "search_spaces.json", export_spaces)
    datasets = dataset_names or config["scope"]["main_datasets"]
    requested_models = model_names or all_models
    results = []
    for dataset_name in datasets:
        dataset = load_named_dataset(root / "data" / "raw", dataset_name)
        splits = outer_splits(dataset, int(config["experiment"]["outer_folds"]), int(config["experiment"]["seed"]))
        write_split_manifest(dataset, splits, run_dir / dataset.name / "outer_split_manifest.csv",
                             int(config["experiment"]["seed"]))
        raw_file = root / "data" / "raw" / ("taiwan/data.csv" if dataset_name == "taiwan" else f"polish/{dataset_name}.arff")
        write_json(run_dir / dataset.name / "dataset_summary.json", {
            "name": dataset.name, "market": dataset.market, "samples": len(dataset.y),
            "raw_predictors": dataset.X.shape[1], "positives": int(dataset.y.sum()),
            "positive_rate": float(dataset.y.mean()), "missing_values": int(dataset.X.isna().sum().sum()),
            "duplicate_groups": None if dataset.groups is None else int(np.unique(dataset.groups).size),
            "data_sha256": file_hash(raw_file),
        })
        chosen_splits = splits[:outer_fold_limit] if outer_fold_limit else splits
        for fold, (train_idx, test_idx) in enumerate(chosen_splits):
            for name in requested_models:
                started = time.perf_counter()
                if name == "revised_csa_net":
                    result = run_hybrid_fold(dataset, fold, train_idx, test_idx, config, run_dir, candidate_limit)
                else:
                    result = run_standard_fold(dataset, name, fold, train_idx, test_idx, config, run_dir, candidate_limit)
                results.append(result)
                LOGGER.info("DONE dataset=%s fold=%d model=%s AP=%.6f elapsed=%.1fs", dataset.name, fold, name,
                            result["metrics_raw"]["auc_pr"], time.perf_counter() - started)
    # Always reconstruct from disk so resumed runs yield a complete ledger.
    complete = []
    for path in run_dir.glob("*/*/fold_*/result.json"):
        complete.append(json.loads(path.read_text(encoding="utf-8")))
    write_json(run_dir / "completed_results.json", complete)
    return complete
