"""Frozen-encoder action probe used by both backbone conditions."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FrozenVisualEncoder(nn.Module):
    """Keeps a visual backbone in eval mode and prevents gradient storage."""

    def __init__(self, backbone: nn.Module, feature_dim: int) -> None:
        super().__init__()
        self.backbone = backbone.eval()
        self.feature_dim = feature_dim
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenVisualEncoder":
        super().train(False)
        self.backbone.eval()
        return self

    @torch.inference_mode()
    def forward(self, image: Tensor) -> Tensor:
        features = self.backbone(image)
        if isinstance(features, (tuple, list)):
            features = features[0]
        if features.ndim != 2 or features.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected [batch, {self.feature_dim}] features, got {tuple(features.shape)}")
        return features


class ActionProbe(nn.Module):
    """Identical lightweight state-plus-visual MLP for each backbone."""

    def __init__(self, visual_dim: int, state_dim: int, action_dim: int, hidden_dims: tuple[int, int] = (512, 256)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = visual_dim + state_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.GELU()))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, visual_features: Tensor, normalized_state: Tensor) -> Tensor:
        if visual_features.ndim != 2 or normalized_state.ndim != 2:
            raise ValueError("Probe inputs must both be rank-2 tensors.")
        return self.network(torch.cat((visual_features, normalized_state), dim=-1))
