from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from csa_formal.data import load_named_dataset
from run_robustness_formal import Loaded, TORCH


RUN = ROOT / "runs" / "formal_v1"
OUT = RUN / "explainability"
OUT.mkdir(parents=True, exist_ok=True)


def original_name(transformed_name: str) -> str:
    return transformed_name.split("::", 1)[-1]


def group_importance(values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    absolute = np.abs(values).mean(axis=0)
    rows = pd.DataFrame({"transformed_feature": feature_names, "importance": absolute})
    rows["feature"] = rows.transformed_feature.map(original_name)
    return rows.groupby("feature", as_index=False).importance.sum().sort_values("importance", ascending=False)


def intervene(X: np.ndarray, feature_names: list[str], selected: set[str]) -> np.ndarray:
    output = X.copy()
    for index, name in enumerate(feature_names):
        if original_name(name) in selected:
            # Median-standardized value and "observed" mask are both zero.
            output[:, index] = 0.0
    return output


def explain_fold(dataset_name: str, model_name: str, fold: int, faithfulness: bool) -> tuple[pd.DataFrame, dict]:
    dataset = load_named_dataset(ROOT / "data" / "raw", dataset_name)
    split = pd.read_csv(RUN / dataset_name / "outer_split_manifest.csv")
    train_idx = split.loc[split.outer_fold != fold, "sample_index"].to_numpy(int)
    test_idx = split.loc[split.outer_fold == fold, "sample_index"].to_numpy(int)
    loaded = Loaded(model_name, RUN / dataset_name / model_name / f"fold_{fold}")
    X_train = loaded.prep.transform(dataset.X.iloc[train_idx])
    X_test = loaded.prep.transform(dataset.X.iloc[test_idx])
    y_test = dataset.y[test_idx]
    rng = np.random.default_rng(910000 + fold + 100 * ["1year", "2year", "3year", "4year", "5year", "taiwan"].index(dataset_name))
    background_idx = rng.choice(len(X_train), min(50, len(X_train)), replace=False)
    explain_idx = rng.choice(len(X_test), min(128, len(X_test)), replace=False)
    masker = shap.maskers.Independent(X_train[background_idx], max_samples=len(background_idx))
    explainer = shap.PermutationExplainer(loaded.predict_transformed, masker,
                                          feature_names=loaded.prep.feature_names, seed=920000 + fold)
    explanation = explainer(X_test[explain_idx], max_evals=2 * X_test.shape[1] + 1,
                            batch_size=64, silent=True)
    values = np.asarray(explanation.values)
    if values.ndim == 3: values = values[..., 0]
    importance = group_importance(values, loaded.prep.feature_names)
    importance["dataset"] = dataset_name
    importance["model"] = model_name
    importance["outer_fold"] = fold
    total = float(importance.importance.sum())
    top10 = set(importance.head(10).feature)
    record = {"dataset": dataset_name, "model": model_name, "outer_fold": fold,
              "n_background": len(background_idx), "n_explained": len(explain_idx),
              "c10": float(importance.head(10).importance.sum() / total) if total else 0.0,
              "top10": json.dumps(list(importance.head(10).feature)),
              "faithfulness_evaluated": faithfulness}
    if faithfulness:
        clean = loaded.predict_transformed(X_test)
        top_probability = loaded.predict_transformed(intervene(X_test, loaded.prep.feature_names, top10))
        clean_ap = float(average_precision_score(y_test, clean))
        top_ap = float(average_precision_score(y_test, top_probability))
        features = importance.feature.tolist()
        random_drops = []
        for _ in range(20):
            chosen = set(rng.choice(features, 10, replace=False))
            probability = loaded.predict_transformed(intervene(X_test, loaded.prep.feature_names, chosen))
            random_drops.append(clean_ap - float(average_precision_score(y_test, probability)))
        record.update({"clean_ap": clean_ap, "top10_intervention_ap": top_ap,
                       "delta_ap_top10": clean_ap - top_ap,
                       "delta_ap_random10_mean": float(np.mean(random_drops)),
                       "delta_ap_random10_sd": float(np.std(random_drops, ddof=1)),
                       "top10_minus_random10": clean_ap - top_ap - float(np.mean(random_drops))})
    np.savez_compressed(OUT / f"shap_{dataset_name}_{model_name}_fold{fold}.npz",
                        sample_indices=test_idx[explain_idx], shap_values=values,
                        transformed_feature_names=np.asarray(loaded.prep.feature_names, dtype=object))
    return importance, record


def stability(importances: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, model), group in importances.groupby(["dataset", "model"]):
        fold_tables = {fold: data.set_index("feature").importance for fold, data in group.groupby("outer_fold")}
        for first, second in itertools.combinations(sorted(fold_tables), 2):
            a, b = fold_tables[first], fold_tables[second]
            features = sorted(set(a.index) | set(b.index))
            av = a.reindex(features, fill_value=0.0)
            bv = b.reindex(features, fill_value=0.0)
            top_a, top_b = set(a.nlargest(10).index), set(b.nlargest(10).index)
            rows.append({"dataset": dataset, "model": model, "fold_a": first, "fold_b": second,
                         "top10_jaccard": len(top_a & top_b) / len(top_a | top_b),
                         "importance_spearman": float(spearmanr(av, bv).statistic)})
    return pd.DataFrame(rows)


def main():
    ranking = pd.read_csv(RUN / "aggregates" / "main_model_ranking.csv")
    tasks = []
    for dataset_name in ["3year", "taiwan"]:
        neural = ranking.loc[(ranking.dataset == dataset_name) & ranking.model.isin(TORCH)].sort_values("auc_pr_rank").iloc[0].model
        for model in ["revised_csa_net", "lightgbm", "xgboost", neural]:
            tasks.extend((dataset_name, model, fold, True) for fold in range(5))
    for dataset_name in ["1year", "2year", "4year", "5year"]:
        tasks.extend((dataset_name, "revised_csa_net", fold, False) for fold in range(5))
    importance_frames, records = [], []
    for task in tasks:
        importance, record = explain_fold(*task)
        importance_frames.append(importance)
        records.append(record)
        print("DONE XAI", task, flush=True)
    importance = pd.concat(importance_frames, ignore_index=True)
    importance.to_csv(OUT / "global_feature_importance_by_fold.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(records).to_csv(OUT / "concentration_faithfulness.csv", index=False, encoding="utf-8-sig")
    stability_frame = stability(importance)
    stability_frame.to_csv(OUT / "outer_fold_explanation_stability.csv", index=False, encoding="utf-8-sig")
    multi = importance.loc[importance.model == "revised_csa_net"].groupby(
        ["dataset", "feature"], as_index=False).importance.mean()
    multi.to_csv(OUT / "multi_horizon_csa_attribution.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
