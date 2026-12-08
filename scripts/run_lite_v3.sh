#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
config=(--config configs/lite_ablations_seed42.yaml --config configs/lite_v3_seed42.yaml)
fixed=runs/lite_v3_seed42
rebuilt=runs/lite_v3_rebuilt_seed42
mkdir -p "$fixed/logs" "$rebuilt/logs"

run() {
  local gpu=$1
  shift
  CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u -m tsgr.exp "$@" "${config[@]}" --seed 42
}

run_mode() {
  local gpu=$1 mode=$2
  run "$gpu" train --mode "$mode"
  for split in validation test; do
    run "$gpu" retrieve --mode "$mode" --split "$split"
  done
}

wait_for_multifield() {
  local producer=${TSGR_V3_EMBED_PID:-}
  if [[ ! -f "$fixed/multifield/manifest.json" && -n "$producer" ]]; then
    while [[ ! -f "$fixed/multifield/manifest.json" ]] && kill -0 "$producer" 2>/dev/null; do
      sleep 15
    done
  fi
  if [[ ! -f "$fixed/multifield/manifest.json" ]]; then
    run "${TSGR_V3_EMBED_GPU:-0}" index
  fi
}

run "" prepare >> "$fixed/logs/prepare.log" 2>&1
wait_for_multifield >> "$fixed/logs/index_queue.log" 2>&1 &
embeddings_pid=$!

run_mode "${TSGR_V3_SFT_GPU:-1}" v3_sft >> "$fixed/logs/v3_sft.log" 2>&1
run_mode "${TSGR_V3_TITLE_GPU:-2}" v3_joint_title >> "$fixed/logs/v3_joint_title.log" 2>&1 &
title_pid=$!

wait "$embeddings_pid"
run_mode "${TSGR_V3_STATIC_GPU:-3}" v3_joint_static >> "$fixed/logs/v3_joint_static.log" 2>&1 &
static_pid=$!
failed=0
wait "$title_pid" || failed=1
wait "$static_pid" || failed=1
(( failed == 0 ))

for split in validation test; do
  run "" evaluate --split "$split" --modes v3_sft v3_joint_title v3_joint_static >> "$fixed/logs/report.log" 2>&1
done

config+=(--config configs/lite_v3_rebuilt_seed42.yaml)
rebuilt_gpu=${TSGR_V3_REBUILT_GPU:-1}
run "" prepare >> "$rebuilt/logs/prepare.log" 2>&1
run "$rebuilt_gpu" index >> "$rebuilt/logs/index.log" 2>&1
run_mode "$rebuilt_gpu" v3_sft >> "$rebuilt/logs/v3_sft.log" 2>&1
run_mode "$rebuilt_gpu" v3_joint_static >> "$rebuilt/logs/v3_joint_static.log" 2>&1
for split in validation test; do
  run "" evaluate --split "$split" --modes v3_sft v3_joint_static >> "$rebuilt/logs/report.log" 2>&1
done
