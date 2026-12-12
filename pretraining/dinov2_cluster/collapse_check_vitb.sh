#!/bin/bash
#SBATCH --job-name=hkv_vitb_collapse
#SBATCH --partition=ampere
#SBATCH --qos=ampere-extd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/collapse_check_vitb/slurm_%j.out
#SBATCH --error=outputs/collapse_check_vitb/slurm_%j.err

# same as collapse_check.sh for ViT-B, output in outputs/collapse_check_vitb/
#   BS=<from mem_probe_vitb.sh> sbatch cluster/collapse_check_vitb.sh

set -uo pipefail
PROJECT=${PROJECT:-$HOME/continue_ssl_pretrain_dinov2}
cd "$PROJECT"
source .venv/bin/activate
export PYTHONPATH="$PROJECT/dinov2:${PYTHONPATH:-}"

: "${BS:?set BS to the batch_size_per_gpu chosen from cluster/mem_probe_vitb.sh}"

CFG="$PROJECT/dinov2/dinov2/configs/train/vitb14_reg4_hyperkvasir_continued.yaml"
OUT="$PROJECT/outputs/collapse_check_vitb/bs_$BS"
mkdir -p "$OUT"
rm -f "$OUT"/training_metrics.json "$OUT"/model_*.rank_*.pth "$OUT"/last_checkpoint.rank_*
nvidia-smi

torchrun --standalone --nproc_per_node=1 -m dinov2.train.train \
  --config-file "$CFG" --output-dir "$OUT" \
  train.batch_size_per_gpu="$BS" \
  train.OFFICIAL_EPOCH_LENGTH=500 \
  optim.epochs=4 \
  optim.warmup_epochs=1

echo ""
echo "=====================  LOSS TRAJECTORY  ====================="
python - <<PY
import json, math
rows = [json.loads(l) for l in open("$OUT/training_metrics.json")]
print(f"{'iter':>6}  {'total':>8}  {'dino_g':>8}  {'dino_l':>8}  {'koleo':>8}  {'ibot':>8}")
for r in rows:
    print(f"{r['iteration']:>6}  {r.get('total_loss',float('nan')):>8.3f}  "
          f"{r.get('dino_global_crops_loss',float('nan')):>8.3f}  "
          f"{r.get('dino_local_crops_loss',float('nan')):>8.3f}  "
          f"{r.get('koleo_loss',float('nan')):>8.3f}  "
          f"{r.get('ibot_loss',float('nan')):>8.3f}")
last = rows[-1]['total_loss']
bad = math.isnan(last) or last < 1.0
print()
print("VERDICT:", "!!! LOOKS LIKE COLLAPSE -- see mitigations in collapse_check.sh's header"
      if bad else "healthy (final total_loss >= 1, no NaN)")
PY
echo "collapse_check (ViT-B) finished: $(date)"
rm -f "$OUT"/model_final.rank_0.pth
