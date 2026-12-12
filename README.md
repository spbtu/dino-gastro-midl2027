# Continued self-supervised pretraining on endoscopic images (HyperKvasir → GastroHUN)

This is the code for our MIDL 2027 paper *Continued Self-Supervised Pretraining of DINO and DINOv2
Architectures on Endoscopic Data for Anatomical Site Classification of the Upper Gastrointestinal Tract*.

We take three generic backbones (DINOv2 ViT-S/14 with registers, DINOv2 ViT-B/14 with registers, DINO ViT-S/16)
and continue their pretraining on ~108k unlabeled images from HyperKvasir.
For each backbone we pick one checkpoint using only the GastroHUN validation set, and then we compare it
with the generic checkpoint on GastroHUN (23 anatomical site classes), with frozen backbone and with partial fine-tuning.

## What is in the repo

| Folder | What it has | Paper |
|---|---|---|
| `preprocessing/` | cleaning of HyperKvasir: manifest, border crop, remove dark images, resize to 256 px, dedup with pHash (108,321 images at the end) | §2.1 |
| `pretraining/dinov2_vendored/` | copy of the official `facebookresearch/dinov2` code + our HyperKvasir dataset, augmentations and the 2 configs (`configs/train/vits14_reg4_hyperkvasir_continued.yaml`, `vitb14_reg4_hyperkvasir_continued.yaml`). What we changed is in `pretraining/MODIFICATIONS.md` | §2.2 |
| `pretraining/dino_vendored/` | copy of the official `facebookresearch/dino` code, we only added `--pretrained_backbone` | §2.2 |
| `pretraining/*_cluster/` | SLURM scripts (smoke test, memory probe, collapse check, full training) and the script that prepares the checkpoints | Table 2 |
| `selection/` | checkpoint selection on the GastroHUN validation set, stage 1 and stage 2 (`pick_checkpoint.py` and the sweep scripts) | §2.3 |
| `downstream/` | the GastroHUN benchmark code for training and testing (`image_classification/`, `utils/`, `official_splits/`), we added `--pretrained_backbone` | §2.4 |
| `slurm/` | the final train/test jobs (generic vs adapted, frozen vs fine-tuned, 3 seeds) and the selection jobs | Table 3 |
| `analysis/` | tables and plots for each experiment | §3 |
| `paper_stats/` | the patient level paired bootstrap and the figures of the paper | §2.4, Fig. 1-2 |
| `results/` | test predictions of all 36 final runs, the bootstrap table and the benchmark table | Table 3 |

## Reproduce the statistics (no GPU)

```bash
pip install numpy pandas matplotlib
python paper_stats/paired_patient_bootstrap.py
python paper_stats/make_forest_plot.py
python paper_stats/make_ranking_plot_bars.py
```

The first script creates `results/paired_patient_bootstrap.csv` (gains, CIs and p-values of Table 3).
The other two make Figure 2 (appendix) and Figure 1 (ranking of the 30 models).
The bootstrap has a fixed seed (`default_rng(0)`) and uses 10,000 resamples of the 58 test patients, so you get exactly the same table.

## Run the whole pipeline (needs GPU)

We ran everything on a SLURM cluster, one A100 40GB for each job.
The statistics and figures above are exactly the same every time, but if you train again (pretraining or downstream)
the numbers will be close but not identical, because GPU kernels and library versions are not deterministic.
The paths in the scripts are the ones from our cluster, see "Path variables" at the end to change them.

### Step 0. Download the data (not included in the repo)

| What | Where |
|---|---|
| HyperKvasir labeled images | https://datasets.simula.no/hyper-kvasir/ (Borgli et al. 2020, doi 10.1038/s41597-020-00622-y). Download the labeled-images zip and unzip it |
| HyperKvasir unlabeled images | same page, the unlabeled-images zip |
| GastroHUN labeled images | Figshare, doi 10.6084/m9.figshare.27308133 (file `Labeled Images.zip`). See also https://github.com/Cimalab-unal/GastroHUN/blob/main/DATASET.md |
| GastroHUN official splits | already in the repo: `downstream/official_splits/image_classification.csv` |
| DINOv2 ViT-S/14 and ViT-B/14 with registers (generic) | downloaded automatically in step 2 from `dl.fbaipublicfiles.com/dinov2/` |
| DINO ViT-S/16 (generic) | https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth (the "backbone only" link in the facebookresearch/dino README) |

The HyperKvasir folders are used in step 1.
The GastroHUN folder needs to have one subfolder per patient (`1`, `2`, ..., `387`). It is used in steps 4 and 5 with `GASTROHUN_DATA`, for example `~/Datasets/GastroHun/Labeled_Images_GastroHun`.
The DINO checkpoint goes in the DINO working folder in step 2.

### Step 1. Clean HyperKvasir (§2.1)

First make the DINOv2 working folder and then run the 3 preprocessing scripts.
Use the folder name `continue_ssl_pretrain_dinov2` because the two yaml configs use it.
If you want another name you have to change `dataset_path` and `pretrained_weights` in the yaml files.

```bash
bash pretraining/make_workdir.sh dinov2 ~/continue_ssl_pretrain_dinov2
W=~/continue_ssl_pretrain_dinov2
python preprocessing/00_build_manifest.py \
    --labeled-root <labeled download>/labeled-images \
    --unlabeled-root <unlabeled download>/unlabeled-images/images --output $W/data/manifest_00.csv
python preprocessing/01_process_images.py --manifest $W/data/manifest_00.csv --output-dir $W/data/hyperkvasir_ssl
python preprocessing/02_dedup.py --images-dir $W/data/hyperkvasir_ssl/images \
    --preprocessing-log $W/data/hyperkvasir_ssl/preprocessing_log.csv --output-dir $W/data/hyperkvasir_ssl
```

At the end you get `$W/data/hyperkvasir_ssl/train_deduped.txt` with 108,321 images.
Then make a Python 3.11 venv in `$W/.venv` and install `requirements_pretraining.txt`.

### Step 2. Prepare the generic checkpoints

```bash
cd $W
python scripts/prepare_pretrained_checkpoint.py --output checkpoints/dinov2_vits14_reg4_pretrain_wrapped_224.pth --target-crop-size 224
python scripts/prepare_pretrained_checkpoint.py \
    --hub-url https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth \
    --output checkpoints/dinov2_vitb14_reg4_pretrain_wrapped_224.pth --target-crop-size 224
```

This downloads the official DINOv2 weights and resizes the position embedding to 224 px.
For DINO, make its working folder, put `dino_deitsmall16_pretrain.pth` in `checkpoints/` and link the images (symlinks, no copy):

```bash
bash pretraining/make_workdir.sh dino ~/continue_ssl_pretrain_dino_v1
cp <downloaded>/dino_deitsmall16_pretrain.pth ~/continue_ssl_pretrain_dino_v1/checkpoints/
cd ~/continue_ssl_pretrain_dino_v1 && bash scripts/prepare_hyperkvasir_imagefolder.sh
```

### Step 3. Continued pretraining (§2.2, 16-26 hours each)

```bash
cd ~/continue_ssl_pretrain_dinov2
sbatch cluster/train_ssl.sh
sbatch cluster/train_ssl_vitb.sh
cd ~/continue_ssl_pretrain_dino_v1
BS=192 sbatch cluster/train_ssl.sh
python scripts/extract_backbones.py
```

- `train_ssl.sh` (DINOv2): ViT-S/14, batch 224
- `train_ssl_vitb.sh`: ViT-B/14, batch 128
- `train_ssl.sh` (DINO): ViT-S/16, batch 192
- `extract_backbones.py` keeps only the backbone from every saved DINO checkpoint

DINOv2 saves a teacher checkpoint every 10,000 iterations in `outputs/full_run*/eval/training_<iter>/` and DINO saves one every 17 epochs.
`smoke_test*`, `mem_probe*` and `collapse_check*` are optional, we ran them before the full training to check that everything works.
The adapted checkpoints are not in the repo, you get them from this step.

### Step 4. Pick one checkpoint per backbone, only with validation data (§2.3)

You need the GastroHUN images (`GASTROHUN_DATA`) and the checkpoints from step 3.

```bash
cd ~/continue_ssl_pretrain_dinov2 && sbatch cluster/downstream_sweep.sh
cd ~/continue_ssl_pretrain_dino_v1 && sbatch cluster/downstream_sweep.sh
CANDS="<3 iterations>" sbatch slurm/train_continued_select.sh
python selection/dinov2_vits/pick_checkpoint.py <3 iterations>
```

- Stage 1 (`downstream_sweep.sh`): linear probe with frozen backbone on all checkpoints. The ranking on the validation set is printed in the job log. For ViT-B use `downstream_sweep_vitb.sh`.
- Stage 2 (`train_continued_select.sh`): the 3 best checkpoints of stage 1 are trained with the full downstream pipeline, frozen and fine-tuned, 1 seed. For ViT-B and DINO use `train_continued_vitb_select.sh` and `train_continued_dino_select.sh`.
- `pick_checkpoint.py` prints the best checkpoint (highest sum of the two validation macro-F1).

The checkpoints we used in the paper (Appendix B): **iteration 69,999** for DINOv2 ViT-S/14, **iteration 49,999** for DINOv2 ViT-B/14 and **epoch 51** (file `checkpoint0051`) for DINO ViT-S/16.

### Step 5. Final comparison generic vs adapted (§2.4 and §3)

12 runs for every backbone (generic/adapted x frozen/fine-tuned x 3 seeds). Run each `test_*` script after the `train_*` one has finished.

```bash
WINNER_ITER=69999 sbatch slurm/train_continued_reg.sh
WINNER_ITER=69999 sbatch slurm/test_continued_reg.sh
WINNER_ITER=49999 sbatch slurm/train_continued_vitb_reg.sh
WINNER_ITER=49999 sbatch slurm/test_continued_vitb_reg.sh
WINNER=checkpoint0051 sbatch slurm/train_continued_dino_reg.sh
WINNER=checkpoint0051 sbatch slurm/test_continued_dino_reg.sh
```

Every run saves a `predict.json` in `$GASTROHUN_REPO/image_classification/output/...`. Our files are already in `results/predictions/`.

### Step 6. Statistics and figures

Run the 3 scripts from "Reproduce the statistics" above.
The scripts in `analysis/` are the comparisons we did for each experiment. They need our old folder structure and the `figure5_dino` data of the benchmark, so you dont need them for the numbers in the paper.

### Path variables

The scripts in `slurm/` take the paths from environment variables. The defaults are the paths on our cluster.

| Variable | What it is | Default |
|---|---|---|
| `VENV` | python venv for the downstream runs | `$HOME/venv` |
| `GASTROHUN_REPO` | the `downstream/` folder of this repo | `$HOME/Gastrohun_official` |
| `GASTROHUN_DATA` | GastroHUN labeled images | `$HOME/Datasets/GastroHun/Labeled_Images_GastroHun` |
| `GASTROHUN_SPLIT` | split csv for the selection scripts | `downstream/official_splits/image_classification.csv` |
| `SSL_REPO_DINOV2`, `SSL_REPO_DINO` | working folders from steps 1-3 | `$HOME/continue_ssl_pretrain_dinov2`, `$HOME/continue_ssl_pretrain_dino_v1` |
| `PROJECT` | working folder for the pretraining and sweep scripts | same as above |

Example: `VENV=~/myenv GASTROHUN_REPO=$PWD/downstream GASTROHUN_DATA=/data/gastrohun sbatch slurm/train_continued_reg.sh`

## Environment

* Pretraining: Python 3.11.7, `torch==2.11.0`, `torchvision==0.26.0`, `xformers==0.0.35` (CUDA 12.8), see `requirements_pretraining.txt`
* Downstream and statistics: Python 3.11.9, `torch==2.13.0`, `pytorch-lightning==2.6.5`, `timm==1.0.28` etc, see `requirements_downstream.txt`

## Hardware and time

One NVIDIA A100 40GB for each pretraining run (Table 2):
- DINOv2 ViT-S/14: 25 h 51 min (batch 224)
- DINO ViT-S/16: 16 h 8 min (batch 192)
- DINOv2 ViT-B/14: 16 h 45 min (batch 128)

## Licenses

See `NOTICE.md`. The downstream code is from the GastroHUN benchmark repo (CC BY-NC 4.0) and the DINO and DINOv2 code is Apache-2.0.
