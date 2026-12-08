#!/usr/bin/env bash
set -euo pipefail

split=${1:-validation}
case "$split" in
  validation|test) ;;
  *)
    echo "Usage: bash scripts/run_lite_rqvae.sh [validation|test]" >&2
    exit 2
    ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
config=(--config configs/lite_ablations_seed42.yaml --config configs/lite_behavior_labels_seed42.yaml
        --config configs/lite_rqvae_seed42.yaml)
log_dir="runs/lite_smoothed_terms_seed42/logs/rqvae/$split"
mkdir -p "$log_dir"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ "$split" == validation ]]; then
  "$python_bin" -u -m tsgr.exp rqvae-index "${config[@]}" --seed 42 |& tee -a "$log_dir/index.log"
  "$python_bin" -u -m tsgr.exp train "${config[@]}" --mode rqvae --seed 42 |& tee -a "$log_dir/train.log"
fi
"$python_bin" -u -m tsgr.exp retrieve "${config[@]}" --mode rqvae --split "$split" --seed 42 \
  |& tee -a "$log_dir/retrieve.log"
"$python_bin" -u -m tsgr.exp evaluate "${config[@]}" --modes rqvae b_exposure c_exposure --split "$split" --seed 42 \
  |& tee -a "$log_dir/report.log"
