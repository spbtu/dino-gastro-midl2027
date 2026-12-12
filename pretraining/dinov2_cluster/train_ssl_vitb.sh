#!/bin/bash
#SBATCH --job-name=hkv_dinov2_vitb_ssl
#SBATCH --partition=ampere
#SBATCH --qos=ampere-extd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=6-00:00:00

# same as train_ssl.sh but for ViT-B, output in outputs/full_run_vitb/
# also 1 GPU (FSDP problem with torch 2.11, see train_ssl.sh)
# check the s/it from collapse_check_vitb.sh first, 100k iterations must finish in 6 days
# if not, make OFFICIAL_EPOCH_LENGTH smaller
#SBATCH --output=outputs/full_run_vitb/slurm_%j.out
#SBATCH --error=outputs/full_run_vitb/slurm_%j.err

set -euo pipefail

PROJECT=${PROJECT:-$HOME/continue_ssl_pretrain_dinov2}
cd "$PROJECT"
source .venv/bin/activate
export PYTHONPATH="$PROJECT/dinov2:${PYTHONPATH:-}"

NGPU=$(nvidia-smi -L | wc -l)
echo "GPUs visible: $NGPU"
nvidia-smi

OUT="$PROJECT/outputs/full_run_vitb"
mkdir -p "$OUT"

# batch size from mem_probe_vitb.sh
: "${BATCH_PER_GPU:?set BATCH_PER_GPU to the value chosen from cluster/mem_probe_vitb.sh}"

torchrun --standalone --nproc_per_node="$NGPU" -m dinov2.train.train \
  --config-file "$PROJECT/dinov2/dinov2/configs/train/vitb14_reg4_hyperkvasir_continued.yaml" \
  --output-dir "$OUT" \
  train.batch_size_per_gpu="$BATCH_PER_GPU"

echo "done: $(date)"
