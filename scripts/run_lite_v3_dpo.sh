#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
export CUDA_VISIBLE_DEVICES="${TSGR_V3_TRAIN_GPU:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
configs=(
  --config configs/lite_ablations_seed42.yaml
  --config configs/lite_v3_seed42.yaml
  --config configs/lite_v3_rebuilt_seed42.yaml
  --config configs/lite_v3_presft_seed42.yaml
  --config configs/lite_v3_dpo_seed42.yaml
)
stage=${1:-}
variant=${2:-original}
usage="Usage: bash $0 {prepare|train|test} [original|top20|top20-long|listwise|listwise-500|listwise-weighted|listwise-weighted-500|listwise-rollout]"
case "$stage" in
  prepare|train|test) ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
case "$variant" in
  original) mode=v3_dpo ;;
  top20) mode=v3_dpo_top20 ;;
  top20-long)
    mode=v3_dpo_top20_long
    configs+=(--config configs/lite_v3_dpo_top20_long_seed42.yaml)
    ;;
  listwise|listwise-500|listwise-weighted|listwise-weighted-500|listwise-rollout)
    mode=v3_dpo_listwise
    configs+=(--config configs/lite_v3_dpo_listwise_seed42.yaml)
    listwise_run=runs/lite_v3_dpo_listwise_seed42
    if [[ "$variant" == listwise-weighted* ]]; then
      configs+=(--config configs/lite_v3_dpo_listwise_weighted_seed42.yaml)
      listwise_run=runs/lite_v3_dpo_listwise_weighted_seed42
    fi
    if [[ "$variant" == listwise-500 ]]; then
      configs+=(--config configs/lite_v3_dpo_listwise_500_seed42.yaml)
      listwise_run=runs/lite_v3_dpo_listwise_500_seed42
    elif [[ "$variant" == listwise-weighted-500 ]]; then
      configs+=(--config configs/lite_v3_dpo_listwise_weighted_500_seed42.yaml)
      listwise_run=runs/lite_v3_dpo_listwise_weighted_500_seed42
    elif [[ "$variant" == listwise-rollout ]]; then
      configs+=(--config configs/lite_v3_dpo_listwise_rollout_seed42.yaml)
      listwise_run=runs/lite_v3_dpo_listwise_rollout_behavior_seed42
    fi
    ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
if [[ "$stage" != prepare || "$mode" != v3_dpo_listwise ]]; then
  "$python_bin" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else "CUDA is unavailable.")'
fi
link_input() {
  local source target
  source=$(realpath -e "$1")
  target=$2
  mkdir -p "$(dirname "$target")"
  if [[ -e "$target" || -L "$target" ]]; then
    if [[ "$(realpath -e "$target")" != "$source" ]]; then
      echo "Unexpected input at $target. Expected $source." >&2
      return 1
    fi
  else
    ln -sT "$source" "$target"
  fi
}
if [[ "$variant" == listwise-rollout ]]; then
  rebuilt=runs/lite_v3_rebuilt_seed42
  baseline="$rebuilt/checkpoint_eval/v3_sft_presft_test_2800_vs_2100"
  link_input "$rebuilt/prepared" "$listwise_run/prepared"
  link_input "$rebuilt/index" "$listwise_run/index"
  link_input "$baseline/models/v3_sft_presft-42" "$listwise_run/models/v3_sft_presft-42"
  if [[ "$stage" == train ]]; then
    link_input runs/lite_v3_dpo_listwise_seed42/retrieval/validation/v3_sft_presft-42 \
      "$listwise_run/retrieval/validation/v3_sft_presft-42"
  elif [[ "$stage" == test ]]; then
    link_input "$baseline/retrieval/test/v3_sft_presft-42" "$listwise_run/retrieval/test/v3_sft_presft-42"
  fi
fi
run() {
  "$python_bin" -u -m tsgr.exp "$@" "${configs[@]}" --seed 42
}
if [[ "$stage" == prepare ]]; then
  run dpo-pairs --mode "$mode"
else
  if [[ "$stage" == train ]]; then
    split=validation
    if [[ "$mode" == v3_dpo_listwise && ! -L "$listwise_run/retrieval/$split/v3_sft_presft-42" ]]; then
      run retrieve --mode v3_sft_presft --split "$split"
    fi
    run train --mode "$mode"
    if [[ "$variant" == listwise*-500 ]]; then
      exit 0
    fi
  else
    split=test
    if [[ "$mode" == v3_dpo_listwise &&
          ! -L "$listwise_run/retrieval/test/v3_sft_presft-42" ]]; then
      run retrieve --mode v3_sft_presft --split "$split"
    fi
  fi
  run retrieve --mode "$mode" --split "$split"
  modes=("$mode" v3_sft_presft)
  if [[ "$mode" == v3_dpo_top20 && "$split" == validation ]]; then
    modes+=(v3_dpo)
  elif [[ "$mode" == v3_dpo_top20_long && "$split" == validation ]]; then
    modes+=(v3_dpo_top20)
  fi
  run evaluate --modes "${modes[@]}" --split "$split"
fi
