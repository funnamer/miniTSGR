#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin=${TSGR_PYTHON:-"$HOME/miniconda3/envs/tsgr/bin/python"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TOKENIZERS_PARALLELISM=false
IFS=, read -r -a gpus <<< "${TSGR_V3_EXPORT_GPUS:-4,5}"
if [[ "${#gpus[@]}" == 0 ]]; then
  echo "Specify at least one GPU in TSGR_V3_EXPORT_GPUS." >&2
  exit 2
fi
target=runs/lite_v3_rebuilt_seed42/retrieval/train/v3_sft_presft-step2800-42
mkdir -p "$target/logs"
exec 9>"$target/.run.lock"
if ! flock -n 9; then
  echo "Train candidate export is already running at $target." >&2
  exit 1
fi

args=(
  --config configs/lite_ablations_seed42.yaml
  --config configs/lite_v3_seed42.yaml
  --config configs/lite_v3_rebuilt_seed42.yaml
  --config configs/lite_v3_presft_seed42.yaml
  --config configs/lite_v3_dpo_seed42.yaml
  --config configs/lite_v3_dpo_listwise_seed42.yaml
  --seed 42 --target "$target" --batch-size "${TSGR_V3_EXPORT_BATCH:-4}"
)
pids=()
stop_workers() {
  if (( ${#pids[@]} )); then
    kill "${pids[@]}" 2>/dev/null || true
    wait || true
  fi
  exit 130
}
trap stop_workers INT TERM
for i in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[i]}" "$python_bin" -u -m tsgr.export_train_candidates worker "${args[@]}" \
    --worker "$i" --workers "${#gpus[@]}" --memory-fraction "${TSGR_V3_EXPORT_MEMORY_FRACTION:-0.2}" \
    >> "$target/logs/worker-$i.log" 2>&1 &
  pids+=("$!")
done
echo "Started SFT step 2800 train export on GPUs ${gpus[*]} (PIDs ${pids[*]})."
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if (( status )); then
  echo "A candidate worker failed. See $target/logs." >&2
  exit "$status"
fi
"$python_bin" -u -m tsgr.export_train_candidates summarize "${args[@]}"
