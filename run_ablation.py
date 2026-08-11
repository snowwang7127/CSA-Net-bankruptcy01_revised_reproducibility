from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from csa_formal.data import load_named_dataset
from csa_formal.hybrid import fit_hybrid, predict_hybrid, probability_logit
from csa_formal.metrics import classification_metrics
from csa_formal.torch_models import MLPBackbone


RUN = ROOT / "runs" / "formal_v1"
OUT = RUN / "ablation"
OUT.mkdir(parents=True, exist_ok=True)


class GlobalResidual(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float, lambda_max: float):
        super().__init__()
        self.residual = MLPBackbone(input_dim + 2, (hidden, max(16, hidden // 2)), dropout)
        self.raw_lambda = nn.Parameter(torch.tensor(-2.0))
        self.lambda_max = lambda_max
        nn.init.zeros_(self.residual.head.weight)
        nn.init.zeros_(self.residual.head.bias)

    def forward(self, x, tree_logit):
        p = torch.sigmoid(tree_logit)
        u = 4 * p * (1 - p)
        augmented = torch.cat([x, tree_logit[:, None], u[:, None]], dim=1)
        amplitude = self.lambda_max * torch.sigmoid(self.raw_lambda).expand_as(tree_logit)
        return tree_logit + amplitude * self.residual(augmented), amplitude


@torch.inference_mode()
def predict(model, X, tree_logit, batch=2048):
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(tree_logit.astype(np.float32))), batch_size=batch)
    out = []
    for xb, tb in loader:
        final, _ = model(xb.cuda(), tb.cuda())
        out.append(torch.sigmoid(final).cpu().numpy())
    return np.concatenate(out)


def fit_global(X, y, tree_logit, params, epochs, seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
    model = GlobalResidual(X.shape[1], int(params["hidden"]), float(params["dropout"]), float(params["lambda_max"])).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    data = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(tree_logit.astype(np.float32)))
    loader = DataLoader(data, batch_size=2048, shuffle=True, generator=torch.Generator().manual_seed(seed),
                        drop_last=(len(data) % 2048 == 1))
    scaler = torch.amp.GradScaler("cuda")
    for _ in range(epochs):
        model.train()
        for xb, yb, tb in loader:
            xb, yb, tb = xb.cuda(), yb.cuda(), tb.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                final, _ = model(xb, tb)
                loss = F.binary_cross_entropy_with_logits(final, yb)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
    return model


def main():
    rows = []
    for dataset_name in ["3year", "taiwan"]:
        dataset = load_named_dataset(ROOT / "data" / "raw", dataset_name)
        split = pd.read_csv(RUN / dataset_name / "outer_split_manifest.csv")
        for fold in range(5):
            fold_dir = RUN / dataset_name / "revised_csa_net" / f"fold_{fold}"
            result = json.loads((fold_dir / "result.json").read_text(encoding="utf-8"))
            prediction = pd.read_csv(fold_dir / "predictions.csv")
            inner = pd.read_csv(fold_dir / "inner_oof_predictions.csv")
            prep = joblib.load(fold_dir / "artifact" / "preprocessor.joblib")
            train_idx = split.loc[split.outer_fold != fold, "sample_index"].to_numpy(int)
            test_idx = split.loc[split.outer_fold == fold, "sample_index"].to_numpy(int)
            X_train, X_test = prep.transform(dataset.X.iloc[train_idx]), prep.transform(dataset.X.iloc[test_idx])
            y_train, y_test = dataset.y[train_idx], dataset.y[test_idx]
            tree_oof_logit = probability_logit(inner.tree_oof_probability.to_numpy(float))
            tree_test = prediction.tree_probability.to_numpy(float)
            tree_test_logit = probability_logit(tree_test)
            threshold = float(result["metrics_raw"]["threshold"])
            base_metrics = classification_metrics(y_test, tree_test, threshold)
            rows.append({"dataset": dataset_name, "outer_fold": fold, "variant": "LightGBM prior",
                         **base_metrics, "train_seconds": 0.0})

            params = result["selected_params"]
            epochs = int(result["final_epochs"])
            started = time.perf_counter()
            global_model = fit_global(X_train, y_train, tree_oof_logit, params, epochs, result["seed"] + 70001)
            global_probability = predict(global_model, X_test, tree_test_logit)
            rows.append({"dataset": dataset_name, "outer_fold": fold, "variant": "LGBM + Residual",
                         **classification_metrics(y_test, global_probability, threshold),
                         "train_seconds": time.perf_counter() - started})

            no_cost = dict(params, alpha=0.0)
            started = time.perf_counter()
            fitted = fit_hybrid(no_cost, X_train, y_train, tree_oof_logit, None, None, None,
                                seed=result["seed"] + 70002, max_epochs=epochs, patience=1,
                                batch_size=2048, fixed_epochs=epochs)
            adaptive_probability, _ = predict_hybrid(fitted.model, X_test, tree_test_logit)
            rows.append({"dataset": dataset_name, "outer_fold": fold, "variant": "CSA-A",
                         **classification_metrics(y_test, adaptive_probability, threshold),
                         "train_seconds": time.perf_counter() - started})

            rows.append({"dataset": dataset_name, "outer_fold": fold, "variant": "CSA-Net",
                         **classification_metrics(y_test, prediction.probability_raw.to_numpy(float), threshold),
                         "train_seconds": result["final_train_seconds"]})

            if dataset_name == "3year":
                value_width = X_train.shape[1] // 2
                X_train_nomask, X_test_nomask = X_train[:, :value_width], X_test[:, :value_width]
                started = time.perf_counter()
                fitted = fit_hybrid(params, X_train_nomask, y_train, tree_oof_logit, None, None, None,
                                    seed=result["seed"] + 70003, max_epochs=epochs, patience=1,
                                    batch_size=2048, fixed_epochs=epochs)
                no_mask_probability, _ = predict_hybrid(fitted.model, X_test_nomask, tree_test_logit)
                no_mask_seconds = time.perf_counter() - started
            else:
                no_mask_probability = prediction.probability_raw.to_numpy(float)
                no_mask_seconds = 0.0
            rows.append({"dataset": dataset_name, "outer_fold": fold, "variant": "CSA-Net w/o correction mask",
                         **classification_metrics(y_test, no_mask_probability, threshold),
                         "train_seconds": no_mask_seconds})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "ablation_fold_metrics.csv", index=False, encoding="utf-8-sig")
    metrics = ["auc_pr", "auc_roc", "f1", "recall", "g_mean", "brier", "ece"]
    summary = frame.groupby(["dataset", "variant"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(OUT / "ablation_summary.csv", index=False, encoding="utf-8-sig")
    print(summary)


if __name__ == "__main__":
    main()
