#!/usr/bin/env bash
# Train the given arms one after the other, resuming after a crash or a busy GPU.
# Usage (from the repository root, Git Bash): bash experiments/long_run/launch.sh [arm ...]
# Arms default to "original mixed"; finished arms (result.json present) are skipped.
# With SEED set, each run and its log carry an _s<seed> suffix. Set PY to use another interpreter.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-/c/Users/Lenovo/Documents/Codex/2026-11-03/an/work/change3d-env/Scripts/python.exe}
RUNS=experiments/long_run/runs
LOG=$RUNS/launch.log
mkdir -p "$RUNS" || exit 1
seed_args=()
suffix=""
if [[ -v SEED ]]; then
  [[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'SEED must be a nonnegative integer' >&2; exit 2; }
  seed_args=(--seed "$SEED")
  suffix="_s$SEED"
fi
(( $# )) || set -- original mixed
for arm in "$@"; do
  case "$arm" in original|mixed|diverse|wide) ;; *) echo "Unknown arm: $arm" >&2; exit 2 ;; esac
  run="$arm$suffix"
  out="$RUNS/$run"
  previous_error=""
  for attempt in $(seq 1 30); do
    [ -f "$out/result.json" ] && break
    resume=""; [ -f "$out/latest.pth" ] && resume="--resume"
    # A run that died before its first save has nothing to resume from: start it again
    [ -z "$resume" ] && rm -f "$out/config.json" "$out/history.jsonl"
    echo "=== $run attempt $attempt $resume $(date '+%F %T')" >> "$LOG"
    touch "$out.log" || exit 1
    first_line=$(( $(wc -l < "$out.log") + 1 ))
    # SetThreadExecutionState keeps Windows from idle-sleeping only while this process runs
    "$PY" -u -c "import ctypes,runpy,sys; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
      experiments/long_run/train_long.py --arm "$arm" "${seed_args[@]}" $resume \
      --file-root D:/CodexData/Change3D/LEVIR-CD-256 --pretrained weights/X3D_L.pyth \
      --output "$out" >> "$out.log" 2>&1
    status=$?
    if (( status == 0 )); then
      [[ -f "$out/result.json" ]] && break
      diagnostic='Training exited without result.json'
    else
      # Ignore earlier attempts and changing progress rows; prefer the final exception message.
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
