"""
Prepares the official DINOv2 ViT-S/14 reg4 checkpoint so we can use it as
student.pretrained_weights in the config.

Two problems:
1. ssl_meta_arch.py does torch.load(path)["model"] but the checkpoint from Meta
   doesnt have a "model" key, so we wrap it.
2. The pos_embed is for 518x518 images (1 + 37*37 = 1370) but we train with 224
   (1 + 16*16 = 257). With strict=False it would just skip pos_embed and it would
   stay random, so we interpolate it (bicubic) to 224 here.
   (the register tokens dont have a pos_embed, only cls + patches)

Usage:
    python scripts/prepare_pretrained_checkpoint.py \
        --output checkpoints/dinov2_vits14_reg4_pretrain_wrapped_224.pth \
        --target-crop-size 224

    # for ViT-B use the other url:
    python scripts/prepare_pretrained_checkpoint.py \
        --hub-url https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth \
        --output checkpoints/dinov2_vitb14_reg4_pretrain_wrapped_224.pth \
        --target-crop-size 224
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_HUB_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth"
PATCH_SIZE = 14


def interpolate_pos_embed(pos_embed: torch.Tensor, target_grid: int) -> torch.Tensor:
    """Resizes pos_embed from (1, 1 + old_grid^2, dim) to (1, 1 + target_grid^2, dim)."""
    dim = pos_embed.shape[-1]
    cls_pos = pos_embed[:, :1]
    patch_pos = pos_embed[:, 1:]
    old_grid = int(round(patch_pos.shape[1] ** 0.5))
    assert old_grid * old_grid == patch_pos.shape[1], "pos_embed patch count is not a perfect square"

    if old_grid == target_grid:
        return pos_embed

    patch_pos = (
        patch_pos.reshape(1, old_grid, old_grid, dim)
        .permute(0, 3, 1, 2)  # channels first for F.interpolate
        .float()
    )
    patch_pos = F.interpolate(
        patch_pos, size=(target_grid, target_grid), mode="bicubic", align_corners=False
    )
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, dim)
    return torch.cat([cls_pos, patch_pos.to(cls_pos.dtype)], dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None,
                        help="the checkpoint from Meta, if not given it is downloaded")
    parser.add_argument("--hub-url", type=str, default=DEFAULT_HUB_URL,
                        help="url for another model, for example vitb14_reg4")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-crop-size", type=int, default=224)
    args = parser.parse_args()

    if args.input is not None:
        state_dict = torch.load(args.input, map_location="cpu")
    else:
        state_dict = torch.hub.load_state_dict_from_url(args.hub_url, map_location="cpu")

    if "model" in state_dict and isinstance(state_dict["model"], dict):
        state_dict = state_dict["model"]  # in case it is already wrapped

    target_grid = args.target_crop_size // PATCH_SIZE
    assert args.target_crop_size % PATCH_SIZE == 0, f"{args.target_crop_size} not divisible by patch {PATCH_SIZE}"

    old_shape = tuple(state_dict["pos_embed"].shape)
    state_dict["pos_embed"] = interpolate_pos_embed(state_dict["pos_embed"], target_grid)
    new_shape = tuple(state_dict["pos_embed"].shape)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state_dict}, args.output)

    print(f"pos_embed: {old_shape} -> {new_shape} (grid {target_grid}x{target_grid} for {args.target_crop_size}px)")
    print(f"parameters: {len(state_dict)}")
    print(f"wrapped checkpoint written to: {args.output}")


if __name__ == "__main__":
    main()
