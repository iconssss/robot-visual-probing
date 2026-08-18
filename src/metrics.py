"""Metrics reported consistently for all action dimensions and backbones."""

from __future__ import annotations

from torch import Tensor


def action_regression_metrics(prediction: Tensor, target: Tensor) -> dict[str, Tensor]:
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("prediction and target must be equal [samples, action_dim] tensors.")
    error = prediction - target
    return {"mse": error.square().mean(), "mae": error.abs().mean(), "per_dimension_mae": error.abs().mean(dim=0)}
