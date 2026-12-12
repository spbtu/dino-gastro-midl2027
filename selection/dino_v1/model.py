"""DINO v1 ViT-S/16 + a linear head for GastroHUN.

The generic and the continued model use the same code, only the weights change.
Our checkpoints (from scripts/extract_backbones.py) are saved as {"model": state_dict}
but the official dino_deitsmall16_pretrain.pth is just the state_dict,
so build_backbone works with both.

set_finetune_mode does the same as frozen_dino in finetuning_models.py of GastroHUN:
the last pct% of the 12 blocks are trained (patch embed only if pct > 95).
"""
import torch
import torch.nn as nn

from vision_transformer import vit_small

EMBED_DIM = 384
DEPTH = 12


def build_backbone(weights_path):
    model = vit_small(patch_size=16)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt and isinstance(ckpt["model"], dict) else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"backbone load mismatch: missing={missing} unexpected={unexpected}")
    return model


class GastroHunClassifier(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(EMBED_DIM, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))  # backbone gives the CLS token (384)


def set_frozen_mode(model):
    """Only the head is trained (for the warmup)."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True


def set_finetune_mode(model, pct):
    """Same as frozen_dino(model_ft, pct) from GastroHUN."""
    for p in model.parameters():
        p.requires_grad = True

    n_frozen = int((100 - pct) * DEPTH / 100)
    model.backbone.patch_embed.requires_grad_(pct > 95)
    for i, block in enumerate(model.backbone.blocks):
        block.requires_grad_(i >= n_frozen)
    return model


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]
