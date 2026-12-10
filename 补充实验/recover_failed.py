"""Retry only the seven recorded non-finite runs with an auditable CSV queue."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

from csv_io import append_csv, completed

FAILED = {
    'SH': (('chronological','fusion_concat',1), ('chronological','fusion_concat',2),
           ('current','fusion_late',1), ('current','fusion_late',3)),
    'ZZ': (('current','fusion_late',1), ('current','fusion_late',2),
           ('current','template_keyvalue',0)),
}


def read_status(path):
    if not path.exists():
        return ''
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows=list(csv.DictReader(stream))
    return rows[-1].get('status', '') if rows else ''


def main(args):
    root=Path(__file__).resolve().parent
    results=root/'results'
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1')
    log=root/f'recovery_console_{args.city}.csv'
    queue=root/f'recovery_queue_{args.city}.csv'
    failed_count=0
    for protocol,variant,seed in FAILED[args.city]:
        name=f'{args.city}_{protocol}_{variant}_seed{seed}'
        original=results/name
        recovered=results/'recovery'/name
        if completed(recovered):
            continue
        if read_status(original/'status.csv')!='failed':
            raise RuntimeError(f'Refusing recovery without the original failed status: {name}')
        if shutil.disk_usage(root).free < 350*1024**2:
            append_csv(queue,dict(time_utc=datetime.now(timezone.utc).isoformat(),
                       run=name,status='paused_low_disk',returncode='',message='Need 350 MiB free'))
            return 2
        command=[sys.executable,str(root/'run_experiment.py'), '--city',args.city,
                 '--variant',variant, '--seed',str(seed), '--split-seed','3',
                 '--protocol',protocol, '--device',args.device,
                 '--output',str(recovered), '--recover-nonfinite']
        append_csv(queue,dict(time_utc=datetime.now(timezone.utc).isoformat(),run=name,
                   status='started',returncode='',message=' '.join(command)))
        with log.open('a',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream)
            if stream.tell()==0:
                writer.writerow(['time_utc','run','message'])
            process=subprocess.Popen(command,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
            for line in process.stdout:
                writer.writerow([datetime.now(timezone.utc).isoformat(),name,line.rstrip()])
                stream.flush()
            code=process.wait()
        final=read_status(recovered/'status.csv')
        if code or final!='completed':
            failed_count+=1
        append_csv(queue,dict(time_utc=datetime.now(timezone.utc).isoformat(),run=name,
                   status=final or 'missing_status',returncode=code,message=''))
    # Both city queues use the same lock as the original experiment launcher.
    with (root/'.analysis.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        analyzed=subprocess.run([sys.executable,str(root/'analyze_results.py'),
                                 '--results-dir',str(results)],capture_output=True,text=True,env=env)
        append_csv(root/'analysis_commands.csv',dict(
            time_utc=datetime.now(timezone.utc).isoformat(),returncode=analyzed.returncode,
            message='recovery_queue_'+args.city+': '+analyzed.stdout+analyzed.stderr))
    return 1 if failed_count or analyzed.returncode else 0


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--city',required=True,choices=('SH','ZZ'))
    parser.add_argument('--device',required=True)
    sys.exit(main(parser.parse_args()))
