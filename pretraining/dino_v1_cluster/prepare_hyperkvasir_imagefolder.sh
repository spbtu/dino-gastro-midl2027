#!/bin/bash
# main_dino.py uses ImageFolder, so it needs data_path/<class>/<image>.
# Our images are all in one folder, so we make a fake class "unlabeled" with
# symlinks to the same 108,321 images we used for DINOv2 (no copy, its 2.6GB).
#
# It also makes a small subset with 256 images for smoke_test.sh and mem_probe.sh
#
#   bash scripts/prepare_hyperkvasir_imagefolder.sh

set -euo pipefail
DINOV2_REPO="${DINOV2_REPO:-$HOME/continue_ssl_pretrain_dinov2}"
SRC_ROOT="$DINOV2_REPO/data/hyperkvasir_ssl"
MANIFEST="$SRC_ROOT/train_deduped.txt"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ -f "$MANIFEST" ] || { echo "MISSING $MANIFEST (is DINOV2_REPO set correctly?)"; exit 1; }

FULL_DIR="$PROJECT/data/hyperkvasir_imagefolder/unlabeled"
SMOKE_DIR="$PROJECT/data/smoke_subset/unlabeled"
mkdir -p "$FULL_DIR" "$SMOKE_DIR"

echo "Linking full corpus into $FULL_DIR ..."
n=0
while IFS= read -r rel; do
  ln -sf "$SRC_ROOT/$rel" "$FULL_DIR/$(basename "$rel")"
  n=$((n + 1))
done < "$MANIFEST"
echo "  linked $n images (full corpus)"

echo "Linking 256-image smoke/probe subset into $SMOKE_DIR ..."
head -n 256 "$MANIFEST" | while IFS= read -r rel; do
  ln -sf "$SRC_ROOT/$rel" "$SMOKE_DIR/$(basename "$rel")"
done
echo "  linked $(ls "$SMOKE_DIR" | wc -l) images (smoke subset)"

echo "done."
