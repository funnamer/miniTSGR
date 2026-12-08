#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
configs=(
  --config configs/lite_ablations_seed42.yaml
  --config configs/lite_v3_seed42.yaml
  --config configs/lite_v3_rebuilt_seed42.yaml
  --config configs/lite_v3_presft_seed42.yaml
  --config configs/lite_v3_dpo_seed42.yaml
  --config configs/lite_v3_dpo_top20_long_seed42.yaml
)
run() {
  "$python_bin" -u -m tsgr.behavior_pairs "$@" "${configs[@]}" --seed 42
}
case "${1:-}" in
  logged)
    run logged
    ;;
  tail)
    IFS=, read -r -a gpus <<< "${TSGR_BEHAVIOR_GPUS:-0}"
    shards=${#gpus[@]}
    run logged
    pids=()
    for i in "${!gpus[@]}"; do
      CUDA_VISIBLE_DEVICES="${gpus[i]}" run tail --shard "$i" --shards "$shards" \
        > "runs/lite_v3_rebuilt_seed42/logs/behavior_tail_${shards}_${i}.log" 2>&1 &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do
      wait "$pid" || status=1
    done
    if [[ "$status" != 0 ]]; then
      echo "Candidate inference failed. See runs/lite_v3_rebuilt_seed42/logs/behavior_tail_${shards}_*.log." >&2
      exit "$status"
    fi
    run summarize --shards "$shards"
    ;;
  *)
    echo "Usage: bash $0 {logged|tail}" >&2
    exit 2
    ;;
esac
