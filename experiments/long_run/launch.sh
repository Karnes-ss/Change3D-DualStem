#!/usr/bin/env bash
# Train the given arms one after the other, resuming after a crash or a busy GPU.
# Usage (from the repository root, Git Bash): bash experiments/long_run/launch.sh [arm ...]
# Arms default to "original mixed"; finished arms (result.json present) are skipped.
# Set PY to use another interpreter.
cd "$(dirname "$0")/../.."
PY=${PY:-/c/Users/Lenovo/Documents/Codex/2026-11-03/an/work/change3d-env/Scripts/python.exe}
RUNS=experiments/long_run/runs
LOG=$RUNS/launch.log
mkdir -p "$RUNS"
for arm in ${@:-original mixed}; do
  out=$RUNS/$arm
  for attempt in $(seq 1 30); do
    [ -f "$out/result.json" ] && break
    resume=""; [ -f "$out/latest.pth" ] && resume="--resume"
    # A run that died before its first save has nothing to resume from: start it again
    [ -z "$resume" ] && rm -f "$out/config.json" "$out/history.jsonl"
    echo "=== $arm attempt $attempt $resume $(date '+%F %T')" >> "$LOG"
    # SetThreadExecutionState keeps Windows from idle-sleeping only while this process runs
    "$PY" -u -c "import ctypes,runpy,sys; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
      experiments/long_run/train_long.py --arm "$arm" $resume \
      --file-root D:/CodexData/Change3D/LEVIR-CD-256 --pretrained weights/X3D_L.pyth \
      --output "$out" >> "$out.log" 2>&1 && continue
    echo "=== $arm failed $(date '+%F %T'); retry in 120s" >> "$LOG"
    sleep 120
  done
  [ -f "$out/result.json" ] || { echo "=== $arm gave up $(date '+%F %T')" >> "$LOG"; exit 1; }
done
echo "=== all done $(date '+%F %T')" >> "$LOG"
