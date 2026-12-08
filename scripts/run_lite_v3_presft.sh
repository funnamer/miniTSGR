#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
export CUDA_VISIBLE_DEVICES="${TSGR_V3_TRAIN_GPU:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false

prepared=runs/lite_v3_rebuilt_seed42/prepared
configs=(
  --config configs/lite_ablations_seed42.yaml
  --config configs/lite_v3_seed42.yaml
  --config configs/lite_v3_rebuilt_seed42.yaml
  --config configs/lite_v3_presft_seed42.yaml
)

"$python_bin" -u -m tsgr.presft_v3 --prepared "$prepared" --seed 42
"$python_bin" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else "CUDA is unavailable. Run the training script on the GPU host.")'
"$python_bin" -u -m tsgr.exp train --mode v3_presft "${configs[@]}" --seed 42
"$python_bin" -u -m tsgr.exp train --mode v3_joint_static "${configs[@]}" --seed 42
for split in validation test; do
  "$python_bin" -u -m tsgr.exp retrieve --mode v3_joint_static --split "$split" "${configs[@]}" --seed 42
  "$python_bin" -u -m tsgr.exp evaluate --modes v3_joint_static --split "$split" "${configs[@]}" --seed 42
done
