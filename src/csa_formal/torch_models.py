from __future__ import annotations

import torch
from pytorch_tabnet.tab_network import TabNetNoEmbeddings
from rtdl_revisiting_models import FTTransformer
from torch import nn
from torch.nn import functional as F


class MLPBackbone(nn.Module):
    def __init__(self, n_features: int, hidden=(256, 128, 64), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_features
        for out in hidden:
            layers.extend([nn.Linear(width, out), nn.BatchNorm1d(out), nn.GELU(), nn.Dropout(dropout)])
            width = out
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.network(x)).squeeze(-1)


class FeatureGate(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Linear(hidden, n_features), nn.Sigmoid())
        self.last_gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.gate(x)
        self.last_gate = weights
        return 2.0 * weights * x


class GatedMLP(nn.Module):
    def __init__(self, n_features: int, hidden=(256, 128, 64), dropout: float = 0.3, gate_hidden: int = 32):
        super().__init__()
        self.feature_gate = FeatureGate(n_features, gate_hidden)
        self.backbone = MLPBackbone(n_features, hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.feature_gate(x))


class OfficialTabNet(nn.Module):
    """Thin nn.Module wrapper around DreamQuark pytorch-tabnet 4.1.0."""

    def __init__(self, n_features: int, params: dict):
        super().__init__()
        self.network = TabNetNoEmbeddings(
            input_dim=n_features, output_dim=1, n_d=int(params["n_d"]), n_a=int(params["n_a"]),
            n_steps=int(params["n_steps"]), gamma=float(params["gamma"]),
            n_independent=2, n_shared=2, virtual_batch_size=int(params.get("virtual_batch_size", 128)),
        )
        # pytorch-tabnet 4.1.0 stores this tensor as a plain attribute, so a
        # direct nn.Module.cuda() would otherwise leave it on CPU.
        group_matrix = self.network.encoder.group_attention_matrix
        delattr(self.network.encoder, "group_attention_matrix")
        self.network.encoder.register_buffer("group_attention_matrix", group_matrix)
        self.mask_loss = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, mask_loss = self.network(x)
        self.mask_loss = mask_loss
        return output.squeeze(-1)


class OfficialFTTransformer(nn.Module):
    """Thin wrapper around Yandex rtdl-revisiting-models 0.0.2."""

    def __init__(self, n_features: int, params: dict):
        super().__init__()
        kwargs = FTTransformer.get_default_kwargs(n_blocks=int(params["n_layers"]))
        kwargs.update(
            d_block=int(params["d_token"]), attention_n_heads=int(params["n_heads"]),
            attention_dropout=float(params.get("attention_dropout", 0.15)),
            ffn_dropout=float(params.get("ffn_dropout", 0.05)), d_out=1,
        )
        self.network = FTTransformer(n_cont_features=n_features, cat_cardinalities=[], **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x, None).squeeze(-1)


class ErrorAwareAdaptiveResidual(nn.Module):
    """Frozen Cost-Sensitive Adaptive correction over a cross-fitted tree logit."""

    def __init__(self, input_dim: int, hidden: int, lambda_max: float, dropout: float = 0.2, gate_hidden: int = 32):
        super().__init__()
        augmented_dim = input_dim + 2
        self.lambda_max = float(lambda_max)
        self.residual = MLPBackbone(augmented_dim, (hidden, max(16, hidden // 2)), dropout)
        self.amplitude = nn.Sequential(nn.Linear(augmented_dim, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
        nn.init.zeros_(self.residual.head.weight)
        nn.init.zeros_(self.residual.head.bias)
        nn.init.zeros_(self.amplitude[-1].weight)
        nn.init.constant_(self.amplitude[-1].bias, -2.0)

    def augmented(self, x: torch.Tensor, tree_logit: torch.Tensor) -> torch.Tensor:
        tree_probability = torch.sigmoid(tree_logit)
        uncertainty = 4.0 * tree_probability * (1.0 - tree_probability)
        return torch.cat([x, tree_logit[:, None], uncertainty[:, None]], dim=1)

    def forward(self, x: torch.Tensor, tree_logit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        augmented = self.augmented(x, tree_logit)
        amplitude = self.lambda_max * torch.sigmoid(self.amplitude(augmented)).squeeze(-1)
        correction = amplitude * self.residual(augmented)
        return tree_logit + correction, amplitude


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probability = torch.sigmoid(logits)
        pt = probability * targets + (1 - probability) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - pt).pow(self.gamma) * bce).mean()


def build_torch_model(name: str, n_features: int, params: dict) -> nn.Module:
    hidden = tuple(params.get("hidden", (256, 128, 64)))
    dropout = float(params.get("dropout", 0.3))
    if name in {"mlp", "mlp_smote", "mlp_focal"}:
        return MLPBackbone(n_features, hidden, dropout)
    if name == "mlp_gate":
        return GatedMLP(n_features, hidden, dropout, int(params.get("gate_hidden", 32)))
    if name == "tabnet":
        return OfficialTabNet(n_features, params)
    if name == "ft_transformer":
        return OfficialFTTransformer(n_features, params)
    raise KeyError(name)
