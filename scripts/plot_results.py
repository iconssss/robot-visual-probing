"""Render portfolio figures solely from committed aggregate CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
COLORS = {"ResNet18": "#E07A5F", "DINOv2 ViT-S/14": "#3D5A80"}


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def data_efficiency() -> None:
    frame = pd.read_csv(RESULTS / "data_efficiency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for encoder, group in frame.groupby("encoder", sort=False):
        group = group.sort_values("train_fraction")
        label = encoder.replace(" ViT-S/14", "")
        axes[0].errorbar(group.train_fraction * 100, group.val_mae_mean, yerr=group.val_mae_std,
                         marker="o", capsize=3, lw=2, color=COLORS[encoder], label=label)
        axes[1].errorbar(group.train_fraction * 100, group.val_mse_mean, yerr=group.val_mse_std,
                         marker="o", capsize=3, lw=2, color=COLORS[encoder], label=label)
    axes[0].set_ylabel("Validation MAE (mean ± subset std)")
    axes[1].set_ylabel("Validation MSE (mean ± subset std)")
    for axis in axes:
        axis.set_xlabel("Training episodes (% of 16-episode pool)")
        axis.set_xticks([12.5, 25, 50, 100])
        axis.set_xticklabels(["12.5", "25", "50", "100"])
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    save(fig, "data_efficiency_mae.png")
    # An MSE sibling is useful when a reader opens the file without the two-panel context.
    fig, axis = plt.subplots(figsize=(5, 3.8))
    for encoder, group in frame.groupby("encoder", sort=False):
        group = group.sort_values("train_fraction")
        axis.errorbar(group.train_fraction * 100, group.val_mse_mean, yerr=group.val_mse_std,
                      marker="o", capsize=3, lw=2, color=COLORS[encoder], label=encoder.replace(" ViT-S/14", ""))
    axis.set(xlabel="Training episodes (% of 16-episode pool)", ylabel="Validation MSE (mean ± subset std)")
    axis.set_xticks([12.5, 25, 50, 100])
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    save(fig, "data_efficiency_mse.png")


def input_ablation() -> None:
    frame = pd.read_csv(RESULTS / "summary.csv")
    keep = frame[frame["input"].isin(["state", "image only", "image + state"])].copy()
    keep["label"] = np.where(keep.encoder.eq("State only"), "State only", keep.encoder + "\n" + keep.input)
    fig, axis = plt.subplots(figsize=(8, 4))
    bars = axis.bar(keep.label, keep.val_mae, color=["#81B29A", "#E07A5F", "#E07A5F", "#3D5A80", "#3D5A80"])
    axis.set_ylabel("Validation MAE")
    axis.set_title("Image-only features do not replace proprioception")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, keep.val_mae):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{value:.3f}", ha="center", fontsize=8)
    save(fig, "input_ablation_mae.png")


def per_dimension() -> None:
    frame = pd.read_csv(RESULTS / "per_dimension_mae.csv")
    fig, axis = plt.subplots(figsize=(10, 4))
    width = 0.38
    for offset, (encoder, group) in zip((-width / 2, width / 2), frame.groupby("encoder", sort=False)):
        group = group.sort_values("dimension")
        axis.bar(group.dimension + offset, group.mae, width, label=encoder.replace(" ViT-S/14", ""), color=COLORS[encoder])
    axis.set(xlabel="Action dimension", ylabel="Validation MAE", xticks=range(14))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    save(fig, "per_action_dimension_mae.png")


def robustness() -> None:
    frame = pd.read_csv(RESULTS / "robustness.csv")
    pivot = frame.pivot(index="encoder", columns="validation_condition", values="val_mae").reindex(COLORS)
    fig, axis = plt.subplots(figsize=(6.6, 4))
    x = np.arange(len(pivot))
    width = 0.34
    for offset, condition in zip((-width / 2, width / 2), pivot.columns):
        axis.bar(x + offset, pivot[condition], width, label=condition, color=("#81B29A" if condition == "clean" else "#F2CC8F"))
    axis.set(xticks=x, xticklabels=[item.replace(" ViT-S/14", "") for item in pivot.index], ylabel="Validation MAE")
    axis.set_title("Single brightness perturbation (exploratory)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    save(fig, "brightness_robustness_mae.png")


if __name__ == "__main__":
    plt.style.use("seaborn-v0_8-whitegrid")
    data_efficiency()
    input_ablation()
    per_dimension()
    robustness()
    print(f"Wrote figures to {FIGURES}")
