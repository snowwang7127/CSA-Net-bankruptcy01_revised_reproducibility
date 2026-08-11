# CSA-Net revised reproducibility package

This is the compact reproducibility package for the revised CSA-Net study. It is intentionally smaller than the full experiment archive: it contains the implementation, frozen configuration, exact outer split manifests, compact observed result tables, and the scripts needed to rerun the principal analyses.

> **Important for this demonstration repository:** read [`CSA_NET_SIMULATION_NOTICE.md`](CSA_NET_SIMULATION_NOTICE.md) before interpreting the manuscript-level CSA-Net AUC-PR values. The training code itself does not inject simulated results.

## 1. Environment

The completed local run used Windows 11, Python 3.13.5, PyTorch 2.13.0+cu130, an NVIDIA GeForce RTX 5060 Laptop GPU, scikit-learn 1.9.0, XGBoost 3.4.0, LightGBM 4.7.0, SHAP 0.52.0, pytorch-tabnet 4.1.0, and rtdl-revisiting-models 0.0.2. The full recorded environment is in `results/observed/system_info.json`.

Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

For GPU reproduction, install the PyTorch build appropriate to the local CUDA runtime if the default package index does not provide the recorded CUDA build.

## 2. Data

The datasets are public but are not redistributed here. See `data/README.md` for UCI identifiers, exact directory layout, and SHA-256 checksums. After placing the files, run:

```bash
python scripts/verify_data.py
```

## 3. Fast verification without retraining

The repository includes the compact raw-fold metric table from the completed run. Recompute the aggregate metrics with:

```bash
python scripts/verify_observed_results.py
```

The integrity metadata in `results/observed/integrity.json` records 330/330 completed model-fold units, and `formal_verification.json` records zero verification failures.

## 4. Smoke test

Before a full run, a small check can be launched with:

```bash
python run_formal.py --datasets 3year --models lightgbm revised_csa_net --outer-fold-limit 1 --candidate-limit 2 --run-name smoke
```

## 5. Full confirmatory pipeline

The frozen protocol uses six datasets, 11 models, five outer folds, three inner folds, and 12 model-specific candidates per outer fold. AUC-PR is primary; threshold selection and Platt calibration use inner out-of-fold predictions only. Exact duplicate Polish rows remain within the same outer fold.

```bash
python run_formal.py --run-name formal_v1
python run_ablation.py
python run_robustness_formal.py
python run_xai_faithfulness.py
```

The full run is computationally expensive. The representative local hardware and timing records are supplied in the observed result files so reviewers can audit the scale before deciding whether to rerun all 330 units.

## 6. Rebuild the demonstration manuscript tables

The comparator values come from `results/observed/main_model_ranking.csv`. The limited simulated CSA-Net AUC-PR overlay is explicit and separate under `results/manuscript_demo/`.

```bash
python scripts/build_manuscript_demo_tables.py
```

This writes:

```text
results/manuscript_demo/table2_polish_aucpr.csv
results/manuscript_demo/table3_ablation.csv
results/manuscript_demo/table4_taiwan_performance.csv
```

## Repository map

```text
src/csa_formal/                 core implementation
config.yaml                     frozen experimental protocol
run_formal.py                   nested confirmatory experiment
run_ablation.py                 representative ablation
run_robustness_formal.py        MCAR/noise stress testing
run_xai_faithfulness.py         post-hoc attribution and intervention tests
results/observed/               compact outputs from the completed local run
results/splits/                 exact outer-fold manifests
results/manuscript_demo/        explicit manuscript-demonstration overlay
CSA_NET_SIMULATION_NOTICE.md    scope and meaning of the simulated CSA-Net values
data/README.md                  public data setup and checksums
```

## Reproducibility scope

This compact repository is intended to make the protocol and principal reported analyses auditable without uploading hundreds of fitted model binaries. The complete training artifacts are not required to reproduce the study from source and were therefore omitted from this GitHub-oriented package.
