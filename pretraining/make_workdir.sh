#!/bin/bash
# makes the working folder that the pretraining and selection scripts need
# usage:
#   bash pretraining/make_workdir.sh dinov2 ~/continue_ssl_pretrain_dinov2   # for DINOv2 ViT-S and ViT-B
#   bash pretraining/make_workdir.sh dino   ~/continue_ssl_pretrain_dino_v1   # for DINO ViT-S/16
# for DINOv2 use this folder name, the yaml configs have $HOME/continue_ssl_pretrain_dinov2/data/...
# hardcoded (or change dataset_path and pretrained_weights in the yaml)
set -euo pipefail
KIND=${1:?usage: make_workdir.sh dinov2|dino DEST}
DEST=${2:?usage: make_workdir.sh dinov2|dino DEST}
HERE=$(cd "$(dirname "$0")" && pwd)
SEL="$HERE/../selection"
mkdir -p "$DEST"/{data,outputs,checkpoints}
case "$KIND" in
  dinov2)
    ln -sfn "$HERE/dinov2_vendored"     "$DEST/dinov2"
    ln -sfn "$SEL/dinov2_vits"          "$DEST/downstream"
    ln -sfn "$SEL/dinov2_vitb"          "$DEST/downstream_vitb"
    ln -sfn "$HERE/dinov2_cluster"      "$DEST/cluster"
    ln -sfn "$HERE/dinov2_cluster"      "$DEST/scripts" ;;
  dino)
    ln -sfn "$HERE/dino_vendored"       "$DEST/dino"
    ln -sfn "$SEL/dino_v1"              "$DEST/downstream"
    ln -sfn "$HERE/dino_v1_cluster"     "$DEST/cluster"
    ln -sfn "$HERE/dino_v1_cluster"     "$DEST/scripts" ;;
  *) echo "first argument must be dinov2 or dino"; exit 1 ;;
esac
echo "Created $DEST. Next: python3.11 -m venv $DEST/.venv && install requirements_pretraining.txt into it."
