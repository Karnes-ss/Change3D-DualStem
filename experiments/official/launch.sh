#!/usr/bin/env bash
# Train the given arms one after the other with the official schedule (Linux, e.g. AutoDL).
# Usage (repository root): bash experiments/official/launch.sh ARM [ARM ...]
# Environment:
#   FILE_ROOT  LEVIR-CD-256 folder (required)
#   PRETRAINED X3D_L.pyth (default weights/X3D_L.pyth)
#   RUNS       output root (default experiments/official/runs)
#   SEED       seed; runs get an _s<seed> suffix when set (default seed 20261126, no suffix)
#   TEACHER    step_80000.pth of an original run (required for arms distill, new_distill and hicd_ft_distill)
#   INIT       step_80000.pth of a diverse run (required for arms hicd_ft, hicd_ft_distill, diverse_ft, recall_ft, dir_ft,
#              rs_ft, rs_dir_ft, full_ft, photo_ft, dual_ft)
#   WORKERS    data loader workers (default 8); PY python interpreter (default python)
# Finished runs (result.json) are skipped, interrupted runs resume from latest.pth, and a run stops
# after two consecutive identical failures. Run it inside tmux or with nohup.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python}
# Batch 16 with the distillation terms peaks at 22.2 GiB on a 24 GB card; without expandable segments the
# allocator fragments and runs out of memory. Allocation only, results are unchanged; used for every arm.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
RUNS=${RUNS:-experiments/official/runs}
LOG=$RUNS/launch.log
: "${FILE_ROOT:?set FILE_ROOT to the LEVIR-CD-256 folder}"
PRETRAINED=${PRETRAINED:-weights/X3D_L.pyth}
WORKERS=${WORKERS:-8}
mkdir -p "$RUNS" || exit 1
seed_args=()
suffix=""
if [[ -v SEED ]]; then
  [[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'SEED must be a nonnegative integer' >&2; exit 2; }
  seed_args=(--seed "$SEED")
  suffix="_s$SEED"
fi
(( $# )) || { echo "Usage: $0 ARM [ARM ...]" >&2; exit 2; }
for arm in "$@"; do
  arm_args=()
  case "$arm" in
    original|mixed|wide|diverse|diverse_new|dual) ;;
    distill|new_distill) [[ -f "${TEACHER:-}" ]] || { echo "TEACHER must point to an original step_80000.pth" >&2; exit 2; }
             arm_args=(--teacher "$TEACHER") ;;
    hicd_ft|hicd_ft_distill)
      # Fine-tuning settings of the supplementary pair (PLAN.md 3.5): 10,000 steps at a tenth of the learning rate
      [[ -f "${INIT:-}" ]] || { echo "INIT must point to a diverse step_80000.pth" >&2; exit 2; }
      arm_args=(--init "$INIT" --steps 10000 --lr 2e-5)
      if [[ $arm == hicd_ft_distill ]]; then
        [[ -f "${TEACHER:-}" ]] || { echo "TEACHER must point to an original step_80000.pth" >&2; exit 2; }
        arm_args+=(--teacher "$TEACHER")
      fi ;;
    diverse_ft|recall_ft|dir_ft|rs_ft|rs_dir_ft|full_ft|photo_ft|dual_ft)
      # Loss study and four-cell study (PLAN.md 3.5): same fine-tuning settings as the hicd_ft pair, started from the
      # same seed's diverse
      [[ -f "${INIT:-}" ]] || { echo "INIT must point to a diverse step_80000.pth" >&2; exit 2; }
      arm_args=(--init "$INIT" --steps 10000 --lr 2e-5) ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
  esac
  run="$arm$suffix"
  out="$RUNS/$run"
  previous_error=""
  for attempt in $(seq 1 30); do
    [ -f "$out/result.json" ] && break
    resume=""; [ -f "$out/latest.pth" ] && resume="--resume"
    # A run that died before its first save has nothing to resume from: start it again
    [ -z "$resume" ] && rm -f "$out/config.json" "$out/history.jsonl"
    echo "=== $run attempt $attempt $resume $(date '+%F %T')" >> "$LOG"
    mkdir -p "$RUNS" && touch "$out.log" || exit 1
    first_line=$(( $(wc -l < "$out.log") + 1 ))
    "$PY" -u experiments/official/train_official.py --arm "$arm" "${seed_args[@]}" "${arm_args[@]}" $resume \
      --file-root "$FILE_ROOT" --pretrained "$PRETRAINED" --num-workers "$WORKERS" \
      --output "$out" >> "$out.log" 2>&1
    status=$?
    if (( status == 0 )); then
      [[ -f "$out/result.json" ]] && break
      diagnostic='Training exited without result.json'
    else
      # Ignore earlier attempts and progress rows; prefer the final exception message.
      diagnostic=$(tail -n "+$first_line" "$out.log" | awk '
        { sub(/\r$/, "") }
        NF && $0 !~ /^\{/ { last = $0 }
        /^[[:alnum:]_.]+(Error|Exception|Interrupt|Exit)(:|$)/ { exception = $0 }
        END { print exception ? exception : last }')
    fi
    error="exit $status: $diagnostic"
    if [[ "$error" == "$previous_error" ]]; then
      echo "=== $run stopped after two consecutive identical failures: $error" | tee -a "$LOG" >&2
      exit 1
    fi
    previous_error="$error"
    echo "=== $run failed $(date '+%F %T') ($error); retry in 120s" >> "$LOG"
    sleep 120
  done
  [ -f "$out/result.json" ] || { echo "=== $run gave up $(date '+%F %T')" >> "$LOG"; exit 1; }
done
echo "=== all done $(date '+%F %T')" >> "$LOG"
