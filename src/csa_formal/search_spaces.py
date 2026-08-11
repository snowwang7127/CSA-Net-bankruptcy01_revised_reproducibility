from __future__ import annotations


def candidates(model: str) -> list[dict]:
    spaces: dict[str, list[dict]] = {
        "logistic_regression": [{"C": value} for value in [0.01, 0.03, 0.1, 0.2, 0.5, 0.8, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0]],
        "random_forest": [
            {"n_estimators": n, "max_depth": depth, "min_samples_leaf": leaf, "max_features": features}
            for n, depth, leaf, features in [
                (300, None, 1, "sqrt"), (400, 12, 2, "sqrt"), (500, 18, 2, 0.5),
                (600, None, 4, 0.7), (300, 8, 2, 0.7), (500, 12, 4, "sqrt"),
                (700, 18, 1, "sqrt"), (700, None, 2, 0.5), (400, 8, 4, 0.5),
                (600, 24, 2, 0.7), (500, None, 6, "sqrt"), (800, 16, 4, 0.5),
            ]
        ],
        "xgboost": [
            {"n_estimators": n, "max_depth": depth, "learning_rate": lr, "subsample": sub, "colsample_bytree": col}
            for n, depth, lr, sub, col in [
                (300, 3, .08, 1.0, .9), (400, 4, .05, .8, .8), (600, 5, .03, .9, .8),
                (350, 6, .05, .8, 1.0), (500, 3, .03, .9, 1.0), (250, 5, .08, .8, .9),
                (700, 4, .02, 1.0, .8), (450, 7, .04, .8, .7), (300, 2, .1, .9, 1.0),
                (550, 6, .025, 1.0, .9), (400, 5, .04, .7, .7), (650, 3, .025, .8, .9),
            ]
        ],
        "lightgbm": [
            {"n_estimators": n, "num_leaves": leaves, "learning_rate": lr, "max_depth": depth, "subsample": sub, "subsample_freq": 1}
            for n, leaves, lr, depth, sub in [
                (250, 15, .08, 8, 1.0), (400, 31, .05, -1, .8), (600, 31, .03, 12, .9),
                (350, 63, .05, 12, .8), (500, 15, .04, -1, .9), (700, 31, .025, -1, .8),
                (300, 63, .07, 10, 1.0), (450, 47, .04, 14, .8), (650, 23, .025, 10, .9),
                (300, 95, .05, 16, .8), (550, 15, .03, 8, 1.0), (500, 63, .03, -1, .9),
            ]
        ],
        "mlp": _mlp_space(),
        "mlp_smote": [dict(p, smote_ratio=r) for p, r in zip(_mlp_space(), [.5, 1.0] * 6)],
        "mlp_focal": [
            dict(p, alpha=a, gamma_focal=g)
            for p, (a, g) in zip(_mlp_space(), [(.75, 1.), (.75, 2.), (.85, 1.), (.85, 2.), (.9, 1.), (.9, 2.)] * 2)
        ],
        "mlp_gate": [dict(p, gate_hidden=g) for p, g in zip(_mlp_space(), [16, 32, 64] * 4)],
        "tabnet": [
            {"n_d": d, "n_a": a, "n_steps": steps, "gamma": gamma, "lr": lr, "virtual_batch_size": 128}
            for d, a, steps, gamma, lr in [
                (8, 8, 3, 1.3, .02), (16, 16, 3, 1.3, .02), (24, 24, 3, 1.5, .01),
                (32, 32, 4, 1.5, .01), (16, 16, 4, 1.7, .03), (32, 16, 3, 1.3, .02),
                (24, 16, 5, 1.5, .005), (32, 32, 5, 1.3, .005), (16, 24, 4, 1.5, .02),
                (48, 32, 3, 1.7, .005), (24, 24, 4, 1.3, .01), (32, 24, 4, 1.5, .01),
            ]
        ],
        "ft_transformer": [
            {"d_token": d, "n_heads": heads, "n_layers": layers, "attention_dropout": ad, "ffn_dropout": fd, "lr": lr}
            for d, heads, layers, ad, fd, lr in [
                (32, 4, 2, .10, .05, 5e-4), (32, 4, 3, .15, .05, 3e-4), (48, 4, 2, .15, .10, 5e-4),
                (48, 8, 3, .20, .05, 3e-4), (64, 8, 2, .10, .05, 3e-4), (64, 8, 3, .15, .10, 2e-4),
                (32, 8, 4, .20, .10, 3e-4), (48, 4, 4, .10, .05, 2e-4), (64, 4, 2, .20, .10, 5e-4),
                (96, 8, 2, .15, .05, 2e-4), (48, 8, 2, .10, .10, 7e-4), (64, 8, 4, .20, .05, 2e-4),
            ]
        ],
        "revised_csa_net": [
            {"hidden": 64, "lambda_max": lam, "alpha": alpha, "gamma": 1.0, "dropout": .2,
             "gate_hidden": 32, "lr": lr, "weight_decay": 1e-4}
            for lam, alpha, lr in [
                (.25, 1., 3e-4), (.25, 1., 1e-3), (.25, 2., 3e-4), (.25, 2., 1e-3),
                (.25, 4., 3e-4), (.25, 4., 1e-3), (.5, 1., 3e-4), (.5, 1., 1e-3),
                (.5, 2., 3e-4), (.5, 2., 1e-3), (.5, 4., 3e-4), (.5, 4., 1e-3),
            ]
        ],
    }
    result = spaces[model]
    if len(result) != 12:
        raise RuntimeError(f"{model} has {len(result)} candidates, expected 12")
    return result


def _mlp_space() -> list[dict]:
    return [
        {"hidden": h, "dropout": d, "lr": lr}
        for h, d, lr in [
            ([256, 128, 64], .2, 1e-3), ([256, 128, 64], .3, 3e-4), ([128, 64, 32], .2, 1e-3),
            ([128, 64], .4, 7e-4), ([256, 128], .2, 7e-4), ([128, 64, 32], .3, 3e-4),
            ([512, 128, 32], .3, 3e-4), ([256, 64], .4, 1e-3), ([128, 64], .2, 3e-4),
            ([256, 128, 64], .4, 7e-4), ([64, 32], .2, 1e-3), ([512, 256, 64], .3, 3e-4),
        ]
    ]


TORCH_MODELS = {"tabnet", "ft_transformer", "mlp", "mlp_smote", "mlp_focal", "mlp_gate"}
