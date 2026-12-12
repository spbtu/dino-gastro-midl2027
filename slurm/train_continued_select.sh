#!/bin/bash
#SBATCH --job-name=gastrohun_cont_select
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/train_cont_select_%A_%a.out
#SBATCH --error=logs/train_cont_select_%A_%a.err

# stage 2 of the selection: the 3 best checkpoints from the sweep are trained
# with the full GastroHUN pipeline (1 seed, unfrozen 0 and 40).
# then pick_checkpoint.py finds the best one for train_continued_reg.sh
#
#   CANDS="39999 59999 79999" sbatch slurm/train_continued_select.sh
#
# 3 checkpoints x 2 (unfrozen 0 / 40) = 6 jobs

set -euo pipefail

# paths (can be changed with env variables)
VENV=${VENV:-$HOME/venv}                              # python venv
GASTROHUN_REPO=${GASTROHUN_REPO:-$HOME/Gastrohun_official}          # the downstream/ folder
GASTROHUN_DATA=${GASTROHUN_DATA:-$HOME/Datasets/GastroHun/Labeled_Images_GastroHun}
SSL_REPO_DINOV2=${SSL_REPO_DINOV2:-$HOME/continue_ssl_pretrain_dinov2}   # DINOv2 pretraining folder
SSL_REPO_DINO=${SSL_REPO_DINO:-$HOME/continue_ssl_pretrain_dino_v1}      # DINO pretraining folder
source "$VENV/bin/activate"

: "${CANDS:?set CANDS to the 3 top iter numbers, e.g. CANDS=\"39999 59999 79999\"}"
read -ra CAND_ARR <<< "$CANDS"
UNFROZENS=(0 40)

ci=$(( SLURM_ARRAY_TASK_ID / 2 ))
ui=$(( SLURM_ARRAY_TASK_ID % 2 ))
CAND=${CAND_ARR[$ci]}
UNFROZEN=${UNFROZENS[$ui]}

SSL_REPO=$SSL_REPO_DINOV2
CKPT="$SSL_REPO/outputs/full_run/eval/training_${CAND}/teacher_checkpoint.pth"
[ -f "$CKPT" ] || { echo "MISSING $CKPT"; exit 1; }

cd $GASTROHUN_REPO/image_classification/scripts
DATA_PATH=$GASTROHUN_DATA
DATA_SPLIT=$GASTROHUN_REPO/official_splits/image_classification.csv
OUTPUT_DIR=$GASTROHUN_REPO/image_classification/output/Complete_agreement_40_repro_unfrozen${UNFROZEN}/dinov2_vits14_reg_cand${CAND}/iter1
mkdir -p "$OUTPUT_DIR"

echo "cand iter $CAND, unfrozen $UNFROZEN, ckpt $CKPT, host $(hostname)"

python train_image_classification.py \
  --model dinov2_vits14_reg \
  --pretrained_backbone "$CKPT" \
  --input_size 224 \
  --nb_classes 23 \
  --num_epochs_warmup 10 \
  --num_epochs_finetuning 100 \
  --early_stopping 10 \
  --lr_warmup 0.001 \
  --lr_finetuning 0.0007 \
  --gamma_finetuning 0.3 \
  --step_size_finetuning 5 \
  --unfrozen_layers "$UNFROZEN" \
  --num_workers 4 \
  --batch_size 40 \
  --data_path "$DATA_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --official_split "$DATA_SPLIT" \
  --label "Complete agreement"

echo "exit $?"; ls -la "$OUTPUT_DIR"
