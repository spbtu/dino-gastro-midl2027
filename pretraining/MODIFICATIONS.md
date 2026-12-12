# Changes to the vendored upstream code

Both trainers are copies of the official repositories. The only differences from upstream are listed here
(checked with `diff -r` against fresh clones of `facebookresearch/dinov2` and `facebookresearch/dino`);
the exact patches are in `patches/`.

## `dinov2_vendored/` (upstream: facebookresearch/dinov2, checked against commit `7764ea0`)

New files (ours):
* `dinov2/data/datasets/hyperkvasir.py`: dataset class for the cleaned HyperKvasir corpus, with exclusion boxes for overlay panels.
* `dinov2/data/hyperkvasir_augmentations.py`: DINOv2 multi-crop augmentation used for HyperKvasir.
* `dinov2/configs/train/vits14_reg4_hyperkvasir_continued.yaml`, `vitb14_reg4_hyperkvasir_continued.yaml`: continued-pretraining configs.

Modified upstream files (see `patches/dinov2_modifications.diff`):
* `dinov2/data/__init__.py`, `dinov2/data/datasets/__init__.py`, `dinov2/data/loaders.py`: register the HyperKvasir dataset and its `exclusion_boxes_csv` option.
* `dinov2/train/train.py`: select the HyperKvasir augmentation when the dataset path says HyperKvasir.
* `dinov2/train/ssl_meta_arch.py`: tolerate the removal of FSDP1's module-level `_streams` in recent PyTorch (needed with torch 2.11; does not change the training maths).

## `dino_vendored/` (upstream: facebookresearch/dino, commit `7c446df`)

* `main_dino.py`: new `--pretrained_backbone` option to start from the generic checkpoint (see `patches/dino_modifications.diff`).
