from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LinearBaseline(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()

        with np.load(checkpoint) as data:
            coef = data["coef"]
            intercept = data["intercept"]
            classes = data["classes"]
            mean = data["mean"]
            std = data["std"]

        n_classes, dimension = coef.shape

        assert np.array_equal(
            classes, np.arange(n_classes)
        ), "UNEXPECTED_LINEAR_CLASS_ORDER"

        assert intercept.shape == (n_classes,)
        assert mean.shape == (dimension,)
        assert std.shape == (dimension,)
        assert np.all(std > 0)

        self.register_buffer(
            "coef", torch.as_tensor(coef, dtype=torch.float64)
        )
        self.register_buffer(
            "bias", torch.as_tensor(intercept, dtype=torch.float64)
        )
        self.register_buffer(
            "mean", torch.as_tensor(mean, dtype=torch.float32)
        )
        self.register_buffer(
            "std", torch.as_tensor(std, dtype=torch.float32)
        )

    def forward(self, z):
        normalized = F.normalize(z.float(), dim=-1)
        standardized = (normalized - self.mean) / self.std

        logits = (
            standardized.double() @ self.coef.T
            + self.bias
        )
        return {"logits": logits}


class MLPBaseline(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()

        ck = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False,
        )

        dimension = int(ck["dimension"])
        hidden = int(ck["hidden"])
        classes = int(ck["classes"])

        self.net = nn.Sequential(
            nn.Linear(dimension, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, classes),
        )

        # Original training checkpoint stores a Sequential
        # state_dict with keys such as 0.weight, 3.weight.
        # Strip a possible "net." prefix only if present.
        state = ck["state_dict"]

        if all(k.startswith("net.") for k in state):
            state = {
                k[len("net."):]: v
                for k, v in state.items()
            }

        self.net.load_state_dict(state, strict=True)

        mean = torch.as_tensor(
            ck["mean"], dtype=torch.float32
        )
        std = torch.as_tensor(
            ck["std"], dtype=torch.float32
        )

        assert mean.shape == (dimension,)
        assert std.shape == (dimension,)
        assert bool((std > 0).all())

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, z):
        normalized = F.normalize(z.float(), dim=-1)
        standardized = (normalized - self.mean) / self.std
        return {"logits": self.net(standardized)}


def load_baseline(encoder, dataset, method, device="cpu"):
    root = (
        Path("results/journal_tables")
        / "frozen_feature_baselines_v1"
    )

    prefix = f"{encoder}_{dataset}"

    if method == "linear":
        model = LinearBaseline(
            root / f"{prefix}_linear.npz"
        )
    elif method == "mlp":
        model = MLPBaseline(
            root / f"{prefix}_mlp_seed42/best.pt"
        )
    else:
        raise ValueError(f"Unknown baseline: {method}")

    model = model.to(device).eval()
    model.requires_grad_(False)

    return model
