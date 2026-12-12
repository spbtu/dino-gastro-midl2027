#!/bin/bash
#SBATCH --job-name=gastrohun_vitb_reg_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --array=0-11
#SBATCH --output=logs/test_vitb_reg_%A_%a.out
#SBATCH --error=logs/test_vitb_reg_%A_%a.err

# test for the 12 models of train_continued_vitb_reg.sh
#   WINNER_ITER=49999 sbatch slurm/test_continued_vitb_reg.sh

set -euo pipefail

# paths (can be changed with env variables)
VENV=${VENV:-$HOME/venv}                              # python venv
GASTROHUN_REPO=${GASTROHUN_REPO:-$HOME/Gastrohun_official}          # the downstream/ folder
GASTROHUN_DATA=${GASTROHUN_DATA:-$HOME/Datasets/GastroHun/Labeled_Images_GastroHun}
SSL_REPO_DINOV2=${SSL_REPO_DINOV2:-$HOME/continue_ssl_pretrain_dinov2}   # DINOv2 pretraining folder
SSL_REPO_DINO=${SSL_REPO_DINO:-$HOME/continue_ssl_pretrain_dino_v1}      # DINO pretraining folder
source "$VENV/bin/activate"

: "${WINNER_ITER:?set WINNER_ITER (same value used for train_continued_vitb_reg.sh)}"

MODEL_KEYS=(generic continued)
UNFROZENS=(0 40)
SEEDS=(1 2 3)
si=$(( SLURM_ARRAY_TASK_ID % 3 ))
ui=$(( (SLURM_ARRAY_TASK_ID / 3) % 2 ))
mi=$(( SLURM_ARRAY_TASK_ID / 6 ))
MODEL_KEY=${MODEL_KEYS[$mi]}; UNFROZEN=${UNFROZENS[$ui]}; SEED=${SEEDS[$si]}

SSL_REPO=$SSL_REPO_DINOV2
case "$MODEL_KEY" in
  generic)   BACKBONE="$SSL_REPO/checkpoints/dinov2_vitb14_reg4_pretrain_wrapped_224.pth" ;;
  continued) BACKBONE="$SSL_REPO/outputs/full_run_vitb/eval/training_${WINNER_ITER}/teacher_checkpoint.pth" ;;
esac

cd $GASTROHUN_REPO/image_classification/scripts
DATA_PATH=$GASTROHUN_DATA
DATA_SPLIT=$GASTROHUN_REPO/official_splits/image_classification.csv
OUTPUT_DIR=$GASTROHUN_REPO/image_classification/output/Complete_agreement_40_repro_vitb_unfrozen${UNFROZEN}/dinov2_vitb14_reg_${MODEL_KEY}/iter${SEED}

echo "model_key $MODEL_KEY, unfrozen $UNFROZEN, seed $SEED, host $(hostname)"

python test_image_classification.py \
  --model dinov2_vitb14_reg \
  --pretrained_backbone "$BACKBONE" \
  --input_size 224 \
  --nb_classes 23 \
  --num_workers 4 \
  --batch_size 40 \
  --model_path "$OUTPUT_DIR/best-model-val_f1_macro.ckpt" \
  --data_path "$DATA_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --official_split "$DATA_SPLIT" \
  --label "Complete agreement"

echo "exit $?"; ls -la "$OUTPUT_DIR"
