# Licenses and attribution

| Component | Origin | License |
|---|---|---|
| `pretraining/dinov2_vendored/` | facebookresearch/dinov2 (+ our HyperKvasir dataset/augmentation/config files) | Apache-2.0 (see `pretraining/dinov2_vendored/LICENSE`); the DINOv2 *model weights* have their own license, see the upstream README |
| `pretraining/dino_vendored/` | facebookresearch/dino (+ our `--pretrained_backbone` option) | Apache-2.0 (see `pretraining/dino_vendored/LICENSE`) |
| `downstream/` | Fork of the GastroHUN benchmark code (Bravo et al., 2025) | CC BY-NC 4.0, kept in `downstream/LICENSE_GastroHUN_benchmark.md`; this covers `image_classification/`, `utils/`, `official_splits/` |
| `selection/` (downstream sweep code) | Ported from the GastroHUN benchmark pipeline | CC BY-NC 4.0 (derived) |
| `preprocessing/`, `slurm/`, `analysis/`, `paper_stats/`, `pretraining/make_workdir.sh`, `results/` tables | Our code (Copyright 2026 the authors of the paper) | Apache-2.0 (see top-level `LICENSE`) |
| `results/predictions/` | Model predictions on the GastroHUN test split (image file names, patient ids, labels, predicted class) | Derived from GastroHUN (CC BY-NC 4.0): non-commercial use with attribution to the GastroHUN authors. Patient numbers are running indices, not real identifiers. |

HyperKvasir and GastroHUN images are not included in this repository.

The adapted checkpoints are not distributed in this repository. They are the output of the pretraining step (see `README.md`).
