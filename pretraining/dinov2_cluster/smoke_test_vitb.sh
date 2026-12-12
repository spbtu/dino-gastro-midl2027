#!/bin/bash
#SBATCH --job-name=hkv_vitb_smoke
#SBATCH --partition=ampere
#SBATCH --qos=ampere-extd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/smoke_vitb/slurm_%j.out
#SBATCH --error=outputs/smoke_vitb/slurm_%j.err

# same as smoke_test.sh for ViT-B
#   sbatch cluster/smoke_test_vitb.sh

set -euo pipefail
PROJECT=${PROJECT:-$HOME/continue_ssl_pretrain_dinov2}
cd "$PROJECT"
source .venv/bin/activate
export PYTHONPATH="$PROJECT/dinov2:${PYTHONPATH:-}"

mkdir -p outputs/smoke_vitb
nvidia-smi

torchrun --standalone --nproc_per_node=1 -m dinov2.train.train \
  --config-file "$PROJECT/dinov2/dinov2/configs/train/vitb14_reg4_hyperkvasir_continued.yaml" \
  --output-dir "$PROJECT/outputs/smoke_vitb" \
  train.batch_size_per_gpu=8 \
  train.OFFICIAL_EPOCH_LENGTH=10 \
  optim.epochs=1 \
  optim.warmup_epochs=0 \
  train.num_workers=4

echo "smoke test (ViT-B) finished: $(date)"
