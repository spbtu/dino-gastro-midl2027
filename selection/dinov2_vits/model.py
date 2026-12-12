"""DINOv2 ViT-S/14 with 4 registers + a linear head for GastroHUN.

The generic and the continued model use the same code, only the weights change:
  kind="wrapped": the generic checkpoint from Meta
                  (checkpoints/dinov2_vits14_reg4_pretrain_wrapped_224.pth, {"model": ...})
  kind="teacher": our checkpoint from the SSL training
                  (outputs/full_run/eval/training_<it>/teacher_checkpoint.pth, {"teacher": ...}),
                  we only keep the backbone.* keys

set_finetune_mode does the same as frozen_dino in finetuning_models.py of GastroHUN:
the last pct% of the 12 blocks are trained (patch embed only if pct > 95).
"""
import torch
import torch.nn as nn

from dinov2.models.vision_transformer import vit_small

EMBED_DIM = 384
DEPTH = 12

_VIT_KWARGS = dict(
    patch_size=14,
    num_register_tokens=4,
    img_size=224,
    block_chunks=0,
    ffn_layer="mlp",
    init_values=1.0e-05,
)


def _load_backbone_state(weights_path, kind):
    ckpt = torch.load(weights_path, map_location="cpu")
    if kind == "wrapped":
        sd = ckpt["model"]
    elif kind == "teacher":
        sd = {k[len("backbone."):]: v for k, v in ckpt["teacher"].items()
              if k.startswith("backbone.")}
    else:
        raise ValueError(f"unknown kind: {kind}")
    return sd


def build_backbone(weights_path, kind):
    model = vit_small(**_VIT_KWARGS)
    sd = _load_backbone_state(weights_path, kind)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("mask_token")]  # not used for inference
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
