"""Export complete-suite progress to CSV, optionally until its queues exit.

This helper does not launch or alter training. It never labels partial or
failed training as completed, and refreshes final analysis after queues exit.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from csv_io import write_csv, append_csv

VARIANTS = ('baseline', 'fusion_concat', 'fusion_late', 'template_paraphrase',
            'template_keyvalue', 'gat', 'graph_lstm')
REQUIRED = ('configuration.csv', 'epochs.csv', 'metrics.csv',
            'legacy_current_metrics.csv', 'per_origin_errors.csv',
            'horizon_metrics.csv', 'graph_nodes.csv', 'gate_observations.csv',
            'label_distribution.csv', 'split_indices.csv')


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def queue_alive(pid):
    path = Path('/proc') / str(pid) / 'cmdline'
    try:
        command = path.read_bytes()
        return b'launch_suite.py' in command or b'recover_failed.py' in command
    except (FileNotFoundError, ProcessLookupError):
        return False


def csv_has_data(path):
    if not path.is_file():
        return False
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return next(csv.DictReader(stream), None) is not None


def snapshot(root, active_queues, analysis_status='pending'):
    results = root / 'results'
    timestamp = datetime.now(timezone.utc).isoformat()
    progress, metrics = [], []
    for city in ('SH', 'ZZ'):
        for protocol in ('current', 'chronological'):
            variants = VARIANTS if protocol == 'current' else ('baseline', 'fusion_concat')
            for seed in range(5):
                for variant in variants:
                    name = f'{city}_{protocol}_{variant}_seed{seed}'
                    directory = results / name
                    recovery_directory = results / 'recovery' / name
                    recovery_states = read_rows(recovery_directory / 'status.csv')
                    recovery_attempt = bool(recovery_states)
                    if recovery_attempt:
                        directory = recovery_directory
                    states = recovery_states if recovery_attempt else read_rows(directory / 'status.csv')
                    state = states[-1] if states else {}
                    status = state.get('status', 'pending')
                    required = REQUIRED + (('termination.csv',) if recovery_attempt else ())
                    missing = [f for f in required if not csv_has_data(directory / f)] if status == 'completed' else []
                    if status == 'completed' and missing:
                        status = 'incomplete_export'
                    epochs = read_rows(directory / 'epochs.csv')
                    last = epochs[-1] if epochs else {}
                    progress.append(dict(run=name, city=city, protocol=protocol, variant=variant,
                        seed=seed, status=status, latest_epoch=last.get('epoch', ''),
                        recovery_attempt=recovery_attempt,
                        recovered_nonfinite=state.get('recovered', ''),
                        source_directory=str(directory),
                        best_epoch=last.get('best_epoch', ''),
                        latest_epoch_seconds=last.get('seconds', ''),
                        elapsed_seconds=state.get('elapsed_seconds', ''),
                        error=state.get('error', ''),
                        missing_exports=';'.join(missing) if status == 'incomplete_export' else '',
                        observed_utc=timestamp))
                    if status == 'completed':
                        for row in read_rows(directory / 'metrics.csv'):
                            if row.get('subset') == 'all':
                                metrics.append(dict(run=name, **row))
    counts = Counter(row['status'] for row in progress)
    if counts['completed'] == len(progress):
        suite_status = {'completed': 'completed', 'failed': 'needs_attention'}.get(
            analysis_status, 'training_completed_analysis_pending')
    else:
        suite_status = 'running' if active_queues else 'needs_attention'
    write_csv(results / 'run_progress.csv', progress)
    if metrics:
        write_csv(results / 'metric_overview.csv', metrics)
    write_csv(results / 'suite_status.csv', [dict(status=suite_status, expected_runs=len(progress),
        completed_runs=counts['completed'], running_runs=counts['running'], pending_runs=counts['pending'],
        failed_runs=counts['failed'], incomplete_exports=counts['incomplete_export'],
        active_queues=active_queues, analysis_status=analysis_status, observed_utc=timestamp)])
    return counts


def analysis_valid(root):
    results = root / 'results'
    expected = {str(p.parent.relative_to(results)) for p in results.rglob('status.csv')
                if read_rows(p) and read_rows(p)[-1].get('status') == 'completed'}
    included = {r['run'] for r in read_rows(results / 'analysis' / 'completed_runs.csv')}
    audit = read_rows(results / 'analysis' / 'analysis_status.csv')
    generation = read_rows(results / 'analysis' / 'analysis_complete.csv')
    required = {'completed_runs.csv', 'collected_metrics.csv', 'metrics_summary.csv',
                'legacy_metrics_summary.csv', 'paired_temporal_bootstrap.csv',
                'graph_reference_analysis.csv', 'graph_seed_stability.csv',
                'analysis_status.csv', 'analysis_parameters.csv'}
    if {r.get('artifact') for r in generation} != required or len(generation) != len(required):
        return False
    try:
        for record in generation:
            path = results / 'analysis' / record['artifact']
            if (int(record['run_count']) != len(included) or
                int(record['size_bytes']) != path.stat().st_size or
                record['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
                return False
    except (OSError, KeyError, ValueError):
        return False
    bad = any(r['status'].startswith(('invalid_', 'missing_', 'duplicate_')) for r in audit)
    return bool(expected) and expected == included and bool(audit) and not bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pids', nargs='*', type=int, default=[])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    while True:
        active = sum(queue_alive(pid) for pid in args.wait_pids)
        counts = snapshot(root, active)
        if not args.wait_pids or not active:
            break
        time.sleep(60)
    if args.wait_pids:
        # Original queue exit codes alone cannot establish complete results.
        with (root / '.analysis.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            code = 0
            if not analysis_valid(root):
                analyzed = subprocess.run([sys.executable, str(root / 'analyze_results.py'),
                    '--results-dir', str(root / 'results')], capture_output=True, text=True)
                code = analyzed.returncode
                append_csv(root / 'analysis_commands.csv', dict(
                    time_utc=datetime.now(timezone.utc).isoformat(), returncode=code,
                    message='final_suite_audit: ' + analyzed.stdout + analyzed.stderr))
        analysis_state = 'completed' if code == 0 and analysis_valid(root) else 'failed'
        snapshot(root, 0, analysis_state)
        return 0 if counts['completed'] == 90 and analysis_state == 'completed' else 1
    print(dict(counts))
    return 0


if __name__ == '__main__':
    sys.exit(main())
