from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from .torch_models import FocalLoss, build_torch_model


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = True


def build_classical(name: str, params: dict, y_train: np.ndarray, seed: int):
    neg, pos = np.bincount(y_train.astype(int), minlength=2)
    ratio = float(neg / max(pos, 1))
    if name == "logistic_regression":
        return LogisticRegression(
            C=params["C"], class_weight="balanced", solver="lbfgs", max_iter=3000, random_state=seed
        )
    if name == "random_forest":
        return RandomForestClassifier(
            **params, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        )
    if name == "xgboost":
        return XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            device="cuda",
            scale_pos_weight=ratio,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=seed,
        )
    if name == "lightgbm":
        return LGBMClassifier(
            **params,
            objective="binary",
            class_weight="balanced",
            reg_lambda=1.0,
            verbosity=-1,
            n_jobs=-1,
            random_state=seed,
        )
    raise KeyError(name)


@dataclass
class TorchFitResult:
    model: nn.Module
    best_epoch: int
    best_score: float
    elapsed_seconds: float
    parameter_count: int
    peak_gpu_mib: float


def _loss_for(name: str, params: dict, y: np.ndarray, device: torch.device):
    if name == "mlp_focal":
        return FocalLoss(float(params.get("alpha", 0.75)), float(params.get("gamma_focal", 2.0)))
    if name in {"tabnet", "ft_transformer"}:
        neg, pos = np.bincount(y.astype(int), minlength=2)
        weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=weight)
    return nn.BCEWithLogitsLoss()


def fit_torch(
    name: str,
    params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    *,
    seed: int,
    device: str = "cuda",
    max_epochs: int = 120,
    patience: int = 15,
    batch_size: int = 512,
    fixed_epochs: int | None = None,
) -> TorchFitResult:
    seed_everything(seed)
    target_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    X_fit = np.asarray(X_train, dtype=np.float32)
    y_fit = np.asarray(y_train, dtype=np.float32)
    if name == "mlp_smote":
        sampler = SMOTE(sampling_strategy=float(params.get("smote_ratio", 1.0)), random_state=seed, k_neighbors=5)
        X_fit, y_fit = sampler.fit_resample(X_fit, y_fit.astype(int))
        y_fit = y_fit.astype(np.float32)
    model = build_torch_model(name, X_fit.shape[1], params).to(target_device)
    criterion = _loss_for(name, params, y_fit.astype(int), target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params.get("lr", 1e-3)), weight_decay=1e-4)
    epochs = int(fixed_epochs or max_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    dataset = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0,
        drop_last=(len(dataset) % batch_size == 1),
    )
    # DreamQuark sparsemax/ghost-BN is more stable in FP32 on this dataset.
    use_amp = target_device.type == "cuda" and name != "tabnet"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
    best_score, best_epoch, stale = -np.inf, 0, 0
    best_state = copy.deepcopy(model.state_dict())
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(target_device), yb.to(target_device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(target_device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(xb), yb)
                if name == "tabnet":
                    loss = loss + 1e-4 * model.mask_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        if X_val is None or y_val is None:
            best_epoch = epoch
            continue
        prediction = predict_torch(model, X_val, target_device, batch_size)
        score = float(average_precision_score(y_val, prediction))
        if score > best_score + 1e-6:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if fixed_epochs is None and stale >= patience:
            break
    if X_val is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(target_device) / (1024**2) if target_device.type == "cuda" else 0.0
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return TorchFitResult(model, best_epoch, best_score, elapsed, count, float(peak))


@torch.inference_mode()
def predict_torch(model: nn.Module, X: np.ndarray, device: torch.device | str, batch_size: int = 1024):
    target = torch.device(device)
    model.eval()
    dataset = TensorDataset(torch.from_numpy(np.asarray(X, dtype=np.float32)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    output = []
    for (xb,) in loader:
        logits = model(xb.to(target))
        output.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(output)
