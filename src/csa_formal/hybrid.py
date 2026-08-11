from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .preprocessing import fit_preprocessor
from .torch_models import ErrorAwareAdaptiveResidual


def probability_logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def make_tree(params: dict, y: np.ndarray, seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        **params, objective="binary", class_weight="balanced", reg_lambda=1.0,
        verbosity=-1, n_jobs=-1, random_state=seed, deterministic=True, force_col_wise=True,
    )


def split_indices(y: np.ndarray, groups: np.ndarray | None, n_splits: int, seed: int):
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


@dataclass
class TreePrior:
    train_inputs: np.ndarray
    eval_inputs: np.ndarray
    oof_probability: np.ndarray
    oof_logit: np.ndarray
    eval_probability: np.ndarray
    eval_logit: np.ndarray
    tree: LGBMClassifier
    preprocessor: object
    elapsed_seconds: float
    fold_manifest: list[dict]


def crossfit_tree_prior(
    raw_train: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray | None,
    raw_eval: pd.DataFrame, preprocess_mode: str, tree_params: dict, seed: int, n_splits: int,
) -> TreePrior:
    started = time.perf_counter()
    oof = np.full(len(y_train), np.nan, dtype=np.float64)
    manifest = []
    for fold, (fit_idx, valid_idx) in enumerate(split_indices(y_train, groups_train, n_splits, seed)):
        if groups_train is not None:
            overlap = len(set(groups_train[fit_idx]) & set(groups_train[valid_idx]))
            if overlap:
                raise RuntimeError("Duplicate-group leakage in tree cross-fitting")
        else:
            overlap = 0
        prep = fit_preprocessor(preprocess_mode, raw_train.iloc[fit_idx])
        tree = make_tree(tree_params, y_train[fit_idx], seed + fold * 101)
        tree.fit(prep.transform(raw_train.iloc[fit_idx]), y_train[fit_idx])
        oof[valid_idx] = tree.predict_proba(prep.transform(raw_train.iloc[valid_idx]))[:, 1]
        manifest.append({"fold": fold, "fit_n": int(len(fit_idx)), "valid_n": int(len(valid_idx)),
                         "duplicate_group_overlap": overlap})
    if not np.isfinite(oof).all():
        raise RuntimeError("Tree OOF coverage is incomplete")
    prep = fit_preprocessor(preprocess_mode, raw_train)
    X_train, X_eval = prep.transform(raw_train), prep.transform(raw_eval)
    tree = make_tree(tree_params, y_train, seed + 999)
    tree.fit(X_train, y_train)
    eval_probability = tree.predict_proba(X_eval)[:, 1]
    return TreePrior(
        X_train, X_eval, oof, probability_logit(oof), eval_probability,
        probability_logit(eval_probability), tree, prep, time.perf_counter() - started, manifest,
    )


@dataclass
class HybridFit:
    model: nn.Module
    best_epoch: int
    best_score: float
    elapsed_seconds: float
    parameter_count: int
    peak_gpu_mib: float


@torch.inference_mode()
def predict_hybrid(model: nn.Module, X: np.ndarray, tree_logit: np.ndarray, batch_size: int = 2048):
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(tree_logit.astype(np.float32))),
                        batch_size=batch_size, shuffle=False)
    probabilities, amplitudes = [], []
    for xb, tb in loader:
        final, amplitude = model(xb.cuda(), tb.cuda())
        probabilities.append(torch.sigmoid(final).float().cpu().numpy())
        amplitudes.append(amplitude.float().cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(amplitudes)


def fit_hybrid(
    params: dict, X_train: np.ndarray, y_train: np.ndarray, tree_train_logit: np.ndarray,
    X_valid: np.ndarray | None, y_valid: np.ndarray | None, tree_valid_logit: np.ndarray | None,
    *, seed: int, max_epochs: int, patience: int, batch_size: int, fixed_epochs: int | None = None,
) -> HybridFit:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = ErrorAwareAdaptiveResidual(
        X_train.shape[1], int(params["hidden"]), float(params["lambda_max"]),
        float(params["dropout"]), int(params["gate_hidden"]),
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    epochs = int(fixed_epochs or max_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    data = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32)),
                         torch.from_numpy(tree_train_logit.astype(np.float32)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0,
                        drop_last=(len(data) % batch_size == 1))
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    torch.cuda.reset_peak_memory_stats()
    best_score, best_epoch, stale = -math.inf, 1, 0
    best_state = copy.deepcopy(model.state_dict())
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, tb in loader:
            xb, yb, tb = xb.cuda(), yb.cuda(), tb.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                final, _ = model(xb, tb)
                element = F.binary_cross_entropy_with_logits(final, yb, reduction="none")
                tree_probability = torch.sigmoid(tb).detach()
                weights = 1.0 + float(params["alpha"]) * yb * (1.0 - tree_probability).pow(float(params["gamma"]))
                loss = (element * weights).mean() / weights.mean().clamp_min(1e-8)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        if X_valid is None:
            best_epoch = epoch
            continue
        probability, _ = predict_hybrid(model, X_valid, tree_valid_logit, batch_size)
        score = float(average_precision_score(y_valid, probability))
        if score > best_score + 1e-6:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if fixed_epochs is None and stale >= patience:
            break
    if X_valid is not None:
        model.load_state_dict(best_state)
    return HybridFit(
        model, best_epoch, best_score, time.perf_counter() - started,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        float(torch.cuda.max_memory_allocated() / 1024**2),
    )
