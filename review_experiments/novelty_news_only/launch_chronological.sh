#!/usr/bin/env bash
set -euo pipefail

city=${1:?Usage: launch_chronological.sh SH|ZZ cuda:0|cuda:1}
device=${2:?Usage: launch_chronological.sh SH|ZZ cuda:0|cuda:1}
case "$city" in SH|ZZ) ;; *) printf 'Invalid city: %s\n' "$city" >&2; exit 2 ;; esac
case "$device" in cuda:0|cuda:1) ;; *) printf 'Invalid device: %s\n' "$device" >&2; exit 2 ;; esac

suite_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$suite_root/../.." && pwd)
python_bin=${PYTHON_BIN:-python3}
if [[ -z ${PYTHON_BIN:-} && -x "$project_root/补充实验/.venv/bin/python" ]]; then
  python_bin="$project_root/补充实验/.venv/bin/python"
fi
news_runner=$suite_root/run_experiment.py
late_runner=$project_root/补充实验/run_experiment.py
mkdir -p "$suite_root/results" "$suite_root/logs"

exec 9>"$suite_root/queue_${city}.lock"
if ! flock -n 9; then
  printf 'A %s queue is already active.\n' "$city" >&2
  exit 2
fi

queue_file=$suite_root/queue_${city}.csv
if [[ ! -e "$queue_file" ]]; then
  printf 'time_utc,run,status\n' > "$queue_file"
fi

for variant in fusion_late news_only; do
  for seed in 0 1 2 3 4; do
    run=${city}_chronological_${variant}_seed${seed}
    output=$suite_root/results/$run
    log=$suite_root/logs/$run.log
    if [[ $variant == news_only ]]; then
      runner=$news_runner
    else
      runner=$late_runner
    fi
    printf '%s,%s,started\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run" >> "$queue_file"
    if "$python_bin" "$runner" \
      --project-root "$project_root" --city "$city" --variant "$variant" \
      --seed "$seed" --split-seed 3 --protocol chronological \
      --device "$device" --output "$output" > "$log" 2>&1; then
      printf '%s,%s,completed\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run" >> "$queue_file"
    else
      printf '%s,%s,failed\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run" >> "$queue_file"
      printf 'Run failed: %s (see %s)\n' "$run" "$log" >&2
      exit 1
    fi
  done
done
