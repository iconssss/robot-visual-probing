"""Load Meta's official DINOv2 ViT-S/14 checkpoint with installed Transformers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from transformers import Dinov2Config, Dinov2Model


def load_dinov2_vits14(checkpoint: str | Path) -> nn.Module:
    """Return an official-weight ViT-S/14 feature extractor with explicit key mapping."""
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Dinov2Config(image_size=518, patch_size=14, hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536)
    model = Dinov2Model(config)
    target: dict[str, torch.Tensor] = {}
    direct = {"cls_token": "embeddings.cls_token", "mask_token": "embeddings.mask_token", "pos_embed": "embeddings.position_embeddings", "norm.weight": "layernorm.weight", "norm.bias": "layernorm.bias"}
    for key, value in source.items():
        if key in direct:
            target[direct[key]] = value
        elif key.startswith("patch_embed.proj."):
            target[key.replace("patch_embed.proj", "embeddings.patch_embeddings.projection")] = value
        elif key.startswith("blocks."):
            parts = key.split(".")
            layer, rest = parts[1], ".".join(parts[2:])
            prefix = f"encoder.layer.{layer}."
            if rest.startswith("attn.qkv."):
                kind = rest.rsplit(".", 1)[1]
                tensor = value.chunk(3, dim=0)
                for name, chunk in zip(("query", "key", "value"), tensor, strict=True):
                    target[f"{prefix}attention.attention.{name}.{kind}"] = chunk
            else:
                replacements = {"attn.proj.": "attention.output.dense.", "mlp.fc1.": "mlp.fc1.", "mlp.fc2.": "mlp.fc2.", "ls1.gamma": "layer_scale1.lambda1", "ls2.gamma": "layer_scale2.lambda1"}
                for old, new in replacements.items():
                    if rest.startswith(old):
                        target[prefix + new + rest[len(old):]] = value
                        break
                else:
                    target[prefix + rest] = value
    incompatible = model.load_state_dict(target, strict=False)
    loaded = len(model.state_dict()) - len(incompatible.missing_keys)
    if loaded / len(model.state_dict()) < 0.95 or incompatible.unexpected_keys:
        raise RuntimeError(f"DINOv2 conversion failed: loaded={loaded}/{len(model.state_dict())}, missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}")
    return model.eval()
