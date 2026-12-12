#!/bin/bash
#SBATCH --job-name=hkv_vitb_memprobe
#SBATCH --partition=ampere
#SBATCH --qos=ampere-extd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/memprobe_vitb/slurm_%j.out
#SBATCH --error=outputs/memprobe_vitb/slurm_%j.err

# same as mem_probe.sh for ViT-B
# ViT-B is ~4x bigger than ViT-S so we try smaller batch sizes
#   sbatch cluster/mem_probe_vitb.sh
# then read the summary at the end of the .out file.

set -uo pipefail
PROJECT=${PROJECT:-$HOME/continue_ssl_pretrain_dinov2}
cd "$PROJECT"
source .venv/bin/activate
export PYTHONPATH="$PROJECT/dinov2:${PYTHONPATH:-}"

CFG="$PROJECT/dinov2/dinov2/configs/train/vitb14_reg4_hyperkvasir_continued.yaml"
mkdir -p outputs/memprobe_vitb
nvidia-smi

CANDIDATES="32 48 64 80 96 128"
RESULTS=()

for BS in $CANDIDATES; do
  echo ""
  echo "=================  batch_size_per_gpu = $BS  ================="
  OUT="outputs/memprobe_vitb/bs_$BS"
  rm -rf "$OUT"; mkdir -p "$OUT"
  LOG="$OUT/run.log"

  timeout 600 torchrun --standalone --nproc_per_node=1 -m dinov2.train.train \
    --config-file "$CFG" --output-dir "$OUT" \
    train.batch_size_per_gpu=$BS \
    train.OFFICIAL_EPOCH_LENGTH=15 \
    optim.epochs=1 \
    optim.warmup_epochs=0 \
    train.num_workers=4 \
    > "$LOG" 2>&1
  RC=$?

  if grep -q "CUDA out of memory\|OutOfMemoryError" "$LOG"; then
    VERDICT="OOM"
  elif [ $RC -eq 124 ]; then
    VERDICT="TIMEOUT(>600s for 15 iters -- treat as too big / too slow)"
  elif [ $RC -ne 0 ]; then
    VERDICT="FAILED rc=$RC (see $LOG)"
  else
    MEM=$(grep -oE "max mem: [0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+")
    SPI=$(grep -oE "s / it\)" "$LOG" >/dev/null && grep -oE "\([0-9.]+ s / it\)" "$LOG" | tail -1)
    VERDICT="OK  peak_mem=${MEM}MB  ${SPI}"
  fi
  echo ">>> BS=$BS : $VERDICT"
  RESULTS+=("BS=$BS : $VERDICT")
  rm -rf "$OUT"
done

echo ""
echo "=========================  SUMMARY  ========================="
for r in "${RESULTS[@]}"; do echo "$r"; done
echo "============================================================"
echo "Pick the largest OK batch, then use ~10-15% below it for the full run."
echo "Set batch_size_per_gpu in vitb14_reg4_hyperkvasir_continued.yaml"
echo "to the batch size you pick here."
echo "memprobe finished: $(date)"
