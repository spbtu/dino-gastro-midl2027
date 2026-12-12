#!/bin/bash
#SBATCH --job-name=gastrohun_dino_cont_reg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/train_dino_cont_reg_%A_%a.out
#SBATCH --error=logs/train_dino_cont_reg_%A_%a.err

# same as train_continued_reg.sh but for DINO ViT-S/16
# 2 models x unfrozen 0/40 x 3 seeds = 12 jobs
#
#   WINNER=checkpoint0051 sbatch slurm/train_continued_dino_reg.sh
#
# array index -> model, unfrozen, seed (see below)

set -euo pipefail

# paths (can be changed with env variables)
VENV=${VENV:-$HOME/venv}                              # python venv
GASTROHUN_REPO=${GASTROHUN_REPO:-$HOME/Gastrohun_official}          # the downstream/ folder
GASTROHUN_DATA=${GASTROHUN_DATA:-$HOME/Datasets/GastroHun/Labeled_Images_GastroHun}
SSL_REPO_DINOV2=${SSL_REPO_DINOV2:-$HOME/continue_ssl_pretrain_dinov2}   # DINOv2 pretraining folder
SSL_REPO_DINO=${SSL_REPO_DINO:-$HOME/continue_ssl_pretrain_dino_v1}      # DINO pretraining folder
source "$VENV/bin/activate"

: "${WINNER:?set WINNER to the backbone checkpoint name chosen in the selection step, e.g. checkpoint0051}"

MODEL_KEYS=(generic continued)
UNFROZENS=(0 40)
SEEDS=(1 2 3)

si=$(( SLURM_ARRAY_TASK_ID % 3 ))
ui=$(( (SLURM_ARRAY_TASK_ID / 3) % 2 ))
mi=$(( SLURM_ARRAY_TASK_ID / 6 ))
MODEL_KEY=${MODEL_KEYS[$mi]}
UNFROZEN=${UNFROZENS[$ui]}
SEED=${SEEDS[$si]}

SSL_REPO=$SSL_REPO_DINO
case "$MODEL_KEY" in
  generic)   BACKBONE="$SSL_REPO/checkpoints/dino_deitsmall16_pretrain.pth" ;;
  continued) BACKBONE="$SSL_REPO/outputs/full_run/backbones/${WINNER}_backbone.pth" ;;
esac
[ -f "$BACKBONE" ] || { echo "MISSING $BACKBONE"; exit 1; }

cd $GASTROHUN_REPO/image_classification/scripts
DATA_PATH=$GASTROHUN_DATA
DATA_SPLIT=$GASTROHUN_REPO/official_splits/image_classification.csv
OUTPUT_DIR=$GASTROHUN_REPO/image_classification/output/Complete_agreement_40_repro_dino_unfrozen${UNFROZEN}/dino_vits16_${MODEL_KEY}/iter${SEED}
mkdir -p "$OUTPUT_DIR"

echo "model_key $MODEL_KEY, unfrozen $UNFROZEN, seed $SEED, backbone $BACKBONE, host $(hostname)"

python train_image_classification.py \
  --model dino_vits16 \
  --pretrained_backbone "$BACKBONE" \
  --seed "$SEED" \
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
