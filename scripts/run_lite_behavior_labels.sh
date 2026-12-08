#!/usr/bin/env bash
set -euo pipefail

split=${1:-validation}
case "$split" in
  validation|test) ;;
  *)
    echo "Usage: bash scripts/run_lite_behavior_labels.sh [validation|test]" >&2
    exit 2
    ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
config=(--config configs/lite_ablations_seed42.yaml --config configs/lite_behavior_labels_seed42.yaml)
seed=42
log_dir="runs/lite_smoothed_terms_seed42/logs/behavior_labels/$split"
mkdir -p "$log_dir"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false

run_branch() {
  local branch=$1 gpu=$2 mode log
  export CUDA_VISIBLE_DEVICES="$gpu"
  for mode in "${branch}_weighted" "${branch}_exposure"; do
    log="$log_dir/$mode-$seed.log"
    if [[ "$split" == validation ]]; then
      echo "GPU $gpu train $mode (seed $seed) -> $log" | tee -a "$log"
      "$python_bin" -u -m tsgr.exp train "${config[@]}" --mode "$mode" --seed "$seed" >> "$log" 2>&1
    fi
    echo "GPU $gpu retrieve $mode ($split, seed $seed) -> $log" | tee -a "$log"
    "$python_bin" -u -m tsgr.exp retrieve "${config[@]}" --mode "$mode" --seed "$seed" --split "$split" >> "$log" 2>&1
  done
}

run_branch b 0 &
b_pid=$!
run_branch c 1 &
c_pid=$!

failed=0
wait "$b_pid" || failed=1
wait "$c_pid" || failed=1
if (( failed )); then
  echo "One or more runs failed. Check $log_dir." >&2
  exit 1
fi

"$python_bin" -u -m tsgr.exp evaluate "${config[@]}" --seed "$seed" --split "$split" \
  --modes b c b_weighted b_exposure c_weighted c_exposure | tee -a "$log_dir/report.log"
