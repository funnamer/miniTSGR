#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
embed_gpu=${TSGR_V3_EMBED_GPU:-0}
train_gpu=${TSGR_V3_TRAIN_GPU:-1}
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false

base_config=(
  --config configs/lite_ablations_seed42.yaml
  --config configs/lite_v3_seed42.yaml
)
rebuilt_config=("${base_config[@]}" --config configs/lite_v3_rebuilt_seed42.yaml)

run() {
  local gpu=$1
  shift
  CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u -m tsgr.exp "$@" --seed 42
}

echo "[1/6] Build multifield BGE embeddings once"
run "$embed_gpu" index "${base_config[@]}"

echo "[2/6] Filter overlong queries and prepare rebuilt-SID data"
run "" prepare "${rebuilt_config[@]}"

echo "[3/6] Rebuild the SID index from multifield embeddings"
run "$embed_gpu" index "${rebuilt_config[@]}"

echo "[4/6] Train personalized weighted SFT"
run "$train_gpu" train --mode v3_sft "${rebuilt_config[@]}"

echo "[5/6] Train joint CTR/CVR VRM"
run "$train_gpu" train --mode v3_joint_static "${rebuilt_config[@]}"

echo "[6/6] Export validation/test candidates and evaluate"
for split in validation test; do
  run "$train_gpu" retrieve --mode v3_sft --split "$split" "${rebuilt_config[@]}"
  run "$train_gpu" retrieve --mode v3_joint_static --split "$split" "${rebuilt_config[@]}"
  run "" evaluate --split "$split" --modes v3_sft v3_joint_static "${rebuilt_config[@]}"
done
