#!/bin/bash
#SBATCH --job-name=hkv_dinov2_ssl
#SBATCH --partition=ampere
#SBATCH --qos=ampere-extd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=6-00:00:00

# only 1 GPU: with more GPUs the FSDP code of dinov2 crashes with torch 2.11.
# with 1 GPU FSDP uses NO_SHARD so that code doesnt run.
# ViT-S is small (~22M params) so 1 A100 is enough anyway
#SBATCH --output=outputs/full_run/slurm_%j.out
#SBATCH --error=outputs/full_run/slurm_%j.err

set -euo pipefail

# add modules here if your cluster needs them
# module load gcc cuda python

PROJECT=${PROJECT:-$HOME/continue_ssl_pretrain_dinov2}
cd "$PROJECT"
source .venv/bin/activate
export PYTHONPATH="$PROJECT/dinov2:${PYTHONPATH:-}"

NGPU=$(nvidia-smi -L | wc -l)
echo "GPUs visible: $NGPU"
nvidia-smi

OUT="$PROJECT/outputs/full_run"
mkdir -p "$OUT"

# batch size from mem_probe.sh
BATCH_PER_GPU=${BATCH_PER_GPU:-224}

torchrun --standalone --nproc_per_node="$NGPU" -m dinov2.train.train \
  --config-file "$PROJECT/dinov2/dinov2/configs/train/vits14_reg4_hyperkvasir_continued.yaml" \
  --output-dir "$OUT" \
  train.batch_size_per_gpu="$BATCH_PER_GPU"

echo "done: $(date)"
