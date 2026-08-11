from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from csa_formal.data import load_named_dataset
from csa_formal.hybrid import predict_hybrid, probability_logit
from csa_formal.torch_models import ErrorAwareAdaptiveResidual, build_torch_model


RUN = ROOT / "runs" / "formal_v1"
OUT = RUN / "robustness"
OUT.mkdir(parents=True, exist_ok=True)
TORCH = {"tabnet", "ft_transformer", "mlp", "mlp_smote", "mlp_focal", "mlp_gate"}


class Loaded:
    def __init__(self, name: str, fold_dir: Path):
        self.name = name
        artifact = fold_dir / "artifact"
        self.meta = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
        self.prep = joblib.load(artifact / "preprocessor.joblib")
        self.hybrid = name == "revised_csa_net"
        if self.hybrid:
            self.tree = joblib.load(artifact / "lightgbm_prior.joblib")
            params = self.meta["params"]
            self.model = ErrorAwareAdaptiveResidual(
                len(self.prep.feature_names), int(params["hidden"]), float(params["lambda_max"]),
                float(params["dropout"]), int(params["gate_hidden"]),
            ).cuda()
            self.model.load_state_dict(torch.load(artifact / "model_state.pt", map_location="cuda"))
            self.model.eval()
        elif name in TORCH:
            self.model = build_torch_model(name, len(self.prep.feature_names), self.meta["params"]).cuda()
            self.model.load_state_dict(torch.load(artifact / "model_state.pt", map_location="cuda"))
            self.model.eval()
        else:
            self.model = joblib.load(artifact / "model.joblib")

    def predict_transformed(self, X: np.ndarray) -> np.ndarray:
        # SHAP's masker promotes masked batches to float64; all fitted neural
        # artifacts were trained in float32, so normalize inference dtype here.
        X = np.asarray(X, dtype=np.float32)
        if self.hybrid:
            tree_p = self.tree.predict_proba(X)[:, 1]
            return predict_hybrid(self.model, X, probability_logit(tree_p))[0]
        if self.name in TORCH:
            from csa_formal.estimators import predict_torch
            return predict_torch(self.model, X, "cuda")
        return self.model.predict_proba(X)[:, 1]

    def predict_raw(self, raw: pd.DataFrame) -> np.ndarray:
        return self.predict_transformed(self.prep.transform(raw))


def main():
    ranking = pd.read_csv(RUN / "aggregates" / "main_model_ranking.csv")
    rows = []
    for dataset_name in ["3year", "taiwan"]:
        data = load_named_dataset(ROOT / "data" / "raw", dataset_name)
        split = pd.read_csv(RUN / dataset_name / "outer_split_manifest.csv")
        neural = ranking.loc[(ranking.dataset == dataset_name) & ranking.model.isin(TORCH)].sort_values("auc_pr_rank").iloc[0].model
        models = ["revised_csa_net", "lightgbm", "xgboost", neural]
        for fold in range(5):
            test_idx = split.loc[split.outer_fold == fold, "sample_index"].to_numpy(int)
            raw = data.X.iloc[test_idx].copy()
            y = data.y[test_idx]
            rng = np.random.default_rng(880000 + fold + (0 if dataset_name == "3year" else 100))
            observed = ~raw.isna().to_numpy()
            uniforms = rng.random(raw.shape)
            noise_base = rng.normal(size=raw.shape).astype(np.float32)
            np.savez_compressed(OUT / f"{dataset_name}_fold{fold}_shared_perturbations.npz",
                                observed=observed, uniforms=uniforms, noise_base=noise_base)
            for model_name in models:
                loaded = Loaded(model_name, RUN / dataset_name / model_name / f"fold_{fold}")
                clean_X = loaded.prep.transform(raw)
                clean_p = loaded.predict_transformed(clean_X)
                clean_ap = float(average_precision_score(y, clean_p))
                for rate in [.1, .2]:
                    stressed_raw = raw.copy()
                    mask = observed & (uniforms < rate)
                    # pandas may expose a read-only view under copy-on-write;
                    # perturb an owned array so the saved formal data stay untouched.
                    values = stressed_raw.to_numpy(dtype=float, copy=True)
                    values[mask] = np.nan
                    stressed_raw = pd.DataFrame(values, columns=raw.columns, index=raw.index)
                    p = loaded.predict_raw(stressed_raw)
                    ap = float(average_precision_score(y, p))
                    rows.append({"dataset": dataset_name, "outer_fold": fold, "model": model_name,
                                 "strongest_neural": neural, "stress_type": "additional_MCAR",
                                 "level": rate, "ap_clean": clean_ap, "ap_stress": ap,
                                 "delta_ap": ap - clean_ap, "retention": ap / clean_ap})
                column_index = {name: i for i, name in enumerate(raw.columns)}
                selected_noise = np.column_stack([noise_base[:, column_index[name]] for name in loaded.prep.columns])
                value_width = len(loaded.prep.columns)
                for sigma in [.1, .2]:
                    stressed_X = clean_X.copy()
                    stressed_X[:, :value_width] += sigma * selected_noise
                    p = loaded.predict_transformed(stressed_X)
                    ap = float(average_precision_score(y, p))
                    rows.append({"dataset": dataset_name, "outer_fold": fold, "model": model_name,
                                 "strongest_neural": neural, "stress_type": "standardized_measurement_noise",
                                 "level": sigma, "ap_clean": clean_ap, "ap_stress": ap,
                                 "delta_ap": ap - clean_ap, "retention": ap / clean_ap})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "robustness_fold_metrics.csv", index=False, encoding="utf-8-sig")
    summary = frame.groupby(["dataset", "model", "stress_type", "level"])[
        ["ap_clean", "ap_stress", "delta_ap", "retention"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(OUT / "robustness_summary.csv", index=False, encoding="utf-8-sig")
    print(summary)


if __name__ == "__main__":
    main()
