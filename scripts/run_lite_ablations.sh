#!/usr/bin/env bash
set -euo pipefail

stage=${1:-}
case "$stage" in
  presft|multi|vrm|test) ;;
  -h|--help)
    echo "Usage: bash scripts/run_lite_ablations.sh {presft|multi|vrm|test}"
    echo "Optional: TSGR_GPUS=0,1,2,3 TSGR_PYTHON=/path/to/python"
    exit 0
    ;;
  *)
    echo "Usage: bash scripts/run_lite_ablations.sh {presft|multi|vrm|test}" >&2
    exit 2
    ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
config=configs/lite_ablations_seed42.yaml
root=runs/lite
log_dir="$root/logs/ablations/$stage"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
IFS=, read -r -a gpus <<< "${TSGR_GPUS:-0,1,2,3}"
seed=42
presft_modes=(presft_control presft)
multi_modes=(single equal weighted)
vrm_modes=(vrm_frozen vrm_control vrm_joint)

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Required artifact missing: $1" >&2
    exit 1
  fi
}

training_ready() {
  local mode=$1 checkpoint="$root/models/$1-$seed"
  [[ -f "$checkpoint/manifest.json" ]] || return 1
  if [[ "$mode" != vrm_frozen ]]; then
    require_file "$checkpoint/backbone.pt"
  fi
  if [[ "$mode" == presft ]]; then
    require_file "$checkpoint/pretrained.pt"
  fi
  if [[ "$mode" == vrm_frozen || "$mode" == vrm_joint ]]; then
    require_file "$checkpoint/ranker.pt"
  fi
}

run_matrix() {
  local action=$1 split=$2 worker index mode log candidates pid failed=0
  shift 2
  local -a tasks=("$@") pids=()

  for worker in "${!gpus[@]}"; do
    (
      export CUDA_VISIBLE_DEVICES="${gpus[$worker]}"
      for ((index=worker; index<${#tasks[@]}; index+=${#gpus[@]})); do
        mode=${tasks[$index]}
        log="$log_dir/$mode-$seed.log"
        candidates="$root/retrieval/$split/$mode-$seed"
        if [[ -f "$candidates/manifest.json" ]]; then
          if [[ "$action" == train ]] && ! training_ready "$mode"; then
            require_file "$root/models/$mode-$seed/manifest.json"
          fi
          require_file "$candidates/candidates.parquet"
          echo "Reuse $candidates" | tee -a "$log"
          continue
        fi
        if [[ "$action" == train ]]; then
          if training_ready "$mode"; then
            echo "Reuse $root/models/$mode-$seed" | tee -a "$log"
          else
            printf '[%s] train seed=%s mode=%s GPU=%s\n' "$(date '+%F %T')" "$seed" "$mode" "${gpus[$worker]}" | tee -a "$log"
            "$python_bin" -u -m tsgr.exp train --config "$config" --mode "$mode" --seed "$seed" >> "$log" 2>&1
          fi
        fi
        printf '[%s] retrieve split=%s seed=%s mode=%s GPU=%s\n' "$(date '+%F %T')" "$split" "$seed" "$mode" "${gpus[$worker]}" | tee -a "$log"
        "$python_bin" -u -m tsgr.exp retrieve --config "$config" --mode "$mode" --seed "$seed" --split "$split" >> "$log" 2>&1
      done
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  if (( failed )); then
    echo "One or more runs failed. Check $log_dir." >&2
    return 1
  fi
}

require_file "$root/index/manifest.json"
mkdir -p "$log_dir"
case "$stage" in
  presft)
    run_matrix train validation "${presft_modes[@]}"
    report_modes=("${presft_modes[@]}")
    ;;
  multi)
    require_file "$root/models/presft-$seed/pretrained.pt"
    run_matrix train validation "${multi_modes[@]}"
    report_modes=("${multi_modes[@]}")
    ;;
  vrm)
    require_file "$root/models/weighted-$seed/backbone.pt"
    require_file "$root/retrieval/validation/weighted-$seed/candidates.parquet"
    run_matrix train validation "${vrm_modes[@]}"
    report_modes=(weighted "${vrm_modes[@]}")
    ;;
  test)
    for mode in a b c; do
      require_file "$root/retrieval/test/$mode-$seed/candidates.parquet"
    done
    for mode in bm25 bge; do
      require_file "$root/retrieval/test/$mode/candidates.parquet"
    done
    for mode in "${presft_modes[@]}" "${multi_modes[@]}" vrm_control vrm_joint; do
      require_file "$root/models/$mode-$seed/backbone.pt"
    done
    require_file "$root/models/vrm_frozen-$seed/ranker.pt"
    require_file "$root/models/vrm_joint-$seed/ranker.pt"

    run_matrix retrieve test "${presft_modes[@]}" "${multi_modes[@]}" vrm_control vrm_joint
    run_matrix retrieve test vrm_frozen
    report_modes=(a b c bm25 bge "${presft_modes[@]}" "${multi_modes[@]}" "${vrm_modes[@]}")
    ;;
esac

split=validation
if [[ "$stage" == test ]]; then split=test; fi
"$python_bin" -u -m tsgr.exp evaluate --config "$config" --modes "${report_modes[@]}" --seed "$seed" --split "$split" | tee -a "$log_dir/report.log"
