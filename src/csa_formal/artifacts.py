from __future__ import annotations

import json
from pathlib import Path

import joblib
import torch

from .estimators import predict_torch
from .search_spaces import TORCH_MODELS
from .torch_models import build_torch_model


def load_artifact(artifact_dir: str | Path, device: str = "cuda"):
    path = Path(artifact_dir)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    preprocessor = joblib.load(path / "preprocessor.joblib")
    platt = joblib.load(path / "platt.joblib")
    name = metadata["model_name"]
    if name in TORCH_MODELS:
        model = build_torch_model(name, len(metadata["feature_names"]), metadata["params"])
        state = torch.load(path / "model_state.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()
        predict = lambda X: predict_torch(model, X, device)
    else:
        model = joblib.load(path / "model.joblib")
        predict = lambda X: model.predict_proba(X)[:, 1]
    return metadata, preprocessor, platt, model, predict

