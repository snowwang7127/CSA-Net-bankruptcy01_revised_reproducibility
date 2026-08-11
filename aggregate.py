from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METRICS = ["auc_roc", "auc_pr", "f1", "recall", "g_mean", "brier", "ece"]


def _holm(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def collect_results(run_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in Path(run_dir).glob("*/*/fold_*/result.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        base = {
            "dataset": result["dataset"],
            "model": result["model"],
            "outer_fold": result["outer_fold"],
            "train_size": result["train_size"],
            "test_size": result["test_size"],
            "selected_candidate_id": result["selected_candidate_id"],
            "selected_inner_auc_pr": result["selected_inner_auc_pr"],
            "tuning_seconds": result["tuning_seconds"],
            "final_train_seconds": result["final_train_seconds"],
            "inference_ms_per_1000": result["inference_ms_per_1000"],
            "parameter_count": result["parameter_count"],
            "peak_gpu_mib": result["peak_gpu_mib"],
        }
        for calibration in ("raw", "platt"):
            row = {**base, "calibration": calibration}
            row.update(result[f"metrics_{calibration}"])
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    numeric = METRICS + [
        "tuning_seconds",
        "final_train_seconds",
        "inference_ms_per_1000",
        "parameter_count",
        "peak_gpu_mib",
    ]
    available = [c for c in numeric if c in folds.columns]
    summary = folds.groupby(["dataset", "model", "calibration"])[available].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def corrected_cv_tests(folds: pd.DataFrame, reference: str = "csa_net") -> pd.DataFrame:
    """Nadeau-Bengio corrected paired t inference plus Wilcoxon sensitivity."""
    rows = []
    raw = folds[folds["calibration"] == "raw"].copy()
    for dataset, data in raw.groupby("dataset"):
        models = sorted(data["model"].unique())
        if reference not in models:
            continue
        ref = data[data["model"] == reference].set_index("outer_fold")
        for metric in METRICS:
            for model in models:
                if model == reference:
                    continue
                other = data[data["model"] == model].set_index("outer_fold")
                joined = ref[[metric, "train_size", "test_size"]].join(
                    other[[metric]], how="inner", rsuffix="_other"
                )
                if len(joined) < 3:
                    continue
                # Positive difference always means reference is better.
                direction = -1.0 if metric in {"brier", "ece"} else 1.0
                diff = direction * (joined[metric] - joined[f"{metric}_other"]).to_numpy(float)
                n = len(diff)
                mean = float(diff.mean())
                variance = float(diff.var(ddof=1))
                test_train_ratio = float((joined["test_size"] / joined["train_size"]).mean())
                corrected_se = float(np.sqrt((1 / n + test_train_ratio) * variance))
                if corrected_se > 0:
                    t_stat = mean / corrected_se
                    p_corrected = float(2 * stats.t.sf(abs(t_stat), df=n - 1))
                    critical = float(stats.t.ppf(0.975, df=n - 1))
                    ci_low, ci_high = mean - critical * corrected_se, mean + critical * corrected_se
                else:
                    t_stat, p_corrected, ci_low, ci_high = np.nan, 1.0, mean, mean
                try:
                    wilcoxon_p = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                except ValueError:
                    wilcoxon_p = 1.0
                effect_dz = float(mean / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan
                rows.append(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "reference": reference,
                        "comparator": model,
                        "n_folds": n,
                        "mean_advantage": mean,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "corrected_t": t_stat,
                        "corrected_p": p_corrected,
                        "wilcoxon_p": wilcoxon_p,
                        "effect_dz": effect_dz,
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["corrected_p_holm"] = np.nan
    result["wilcoxon_p_holm"] = np.nan
    for (_, metric), index in result.groupby(["dataset", "metric"]).groups.items():
        idx = list(index)
        result.loc[idx, "corrected_p_holm"] = _holm(result.loc[idx, "corrected_p"].to_numpy())
        result.loc[idx, "wilcoxon_p_holm"] = _holm(result.loc[idx, "wilcoxon_p"].to_numpy())
    return result


def artifact_sizes(run_dir: str | Path) -> pd.DataFrame:
    rows = []
    for artifact in Path(run_dir).glob("*/*/fold_*/artifact"):
        size = sum(path.stat().st_size for path in artifact.rglob("*") if path.is_file())
        fold_dir = artifact.parent
        rows.append(
            {
                "dataset": fold_dir.parents[1].name,
                "model": fold_dir.parents[0].name,
                "outer_fold": int(fold_dir.name.split("_")[-1]),
                "model_artifact_mib": size / 1024**2,
            }
        )
    return pd.DataFrame(rows)


def write_aggregates(run_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    output = run_dir / "aggregates"
    output.mkdir(parents=True, exist_ok=True)
    folds = collect_results(run_dir)
    sizes = artifact_sizes(run_dir)
    if not sizes.empty:
        folds = folds.merge(sizes, on=["dataset", "model", "outer_fold"], how="left")
    folds.to_csv(output / "fold_metrics.csv", index=False)
    summarize(folds).to_csv(output / "performance_summary.csv", index=False)
    corrected_cv_tests(folds).to_csv(output / "corrected_cv_tests.csv", index=False)
