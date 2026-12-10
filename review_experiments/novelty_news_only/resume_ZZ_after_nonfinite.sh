#!/usr/bin/env bash
set -euo pipefail

suite_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$suite_root/../.." && pwd)
python_bin=${PYTHON_BIN:-python3}
if [[ -z ${PYTHON_BIN:-} && -x "$project_root/补充实验/.venv/bin/python" ]]; then
  python_bin="$project_root/补充实验/.venv/bin/python"
fi
queue_file=$suite_root/queue_ZZ.csv

mkdir -p "$suite_root/results/failed_attempts" "$suite_root/logs/failed_attempts"
exec 9>"$suite_root/queue_ZZ.lock"
if ! flock -n 9; then
  printf 'The ZZ queue is already active.\n' >&2
  exit 2
fi

for variant in fusion_late news_only; do
  for seed in 0 1 2 3 4; do
    if [[ $variant == fusion_late && $seed -lt 2 ]]; then
      continue
    fi

    run=ZZ_chronological_${variant}_seed${seed}
    output=$suite_root/results/$run
    log=$suite_root/logs/$run.log
    if [[ -f $output/status.csv ]] && "$python_bin" -c '
import csv
import sys
with open(sys.argv[1], encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
sys.exit(0 if len(rows) == 1 and rows[0].get("status") in {"completed", "reduced_budget_completed"} else 1)
' "$output/status.csv"; then
      printf 'Already completed: %s\n' "$run"
      continue
    fi

    if [[ -e $output || -e $log ]]; then
      stamp=$(date -u +%Y%m%dT%H%M%SZ)
      if [[ -e $output ]]; then
        mv "$output" "$suite_root/results/failed_attempts/${run}_${stamp}"
      fi
      if [[ -e $log ]]; then
        mv "$log" "$suite_root/logs/failed_attempts/${run}_${stamp}.log"
      fi
    fi

    if [[ $variant == news_only ]]; then
      runner=$suite_root/run_experiment.py
    else
      runner=$project_root/补充实验/run_experiment.py
    fi
    printf '%s,%s,started\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run" >> "$queue_file"
    if "$python_bin" "$runner" \
      --project-root "$project_root" --city ZZ --variant "$variant" \
      --seed "$seed" --split-seed 3 --protocol chronological \
      --device cuda:1 --recover-nonfinite --output "$output" > "$log" 2>&1; then
      printf '%s,%s,completed\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run" >> "$queue_file"
    else
      printf '%s,%s,failed\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run" >> "$queue_file"
      printf 'Run failed: %s (see %s)\n' "$run" "$log" >&2
      exit 1
    fi
  done
done
