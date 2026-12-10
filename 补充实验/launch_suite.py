"""Run a sequential GPU queue with durable CSV progress and restart support."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

from csv_io import append_csv, completed, write_csv


def main(args):
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    root = Path(__file__).resolve().parent
    results = root / ('smoke_results' if args.smoke else 'results')
    results.mkdir(exist_ok=True)
    queue = root / f'queue_{args.city}_{"smoke" if args.smoke else "full"}.csv'
    manifest = []
    for protocol, variants, seeds in [('current', args.variants, args.seeds)]:
        for seed in seeds:
            for variant in variants:
                manifest.append((protocol,variant,seed))
    if args.chronological and not args.smoke:
        for seed in args.seeds:
            for variant in ('baseline','fusion_concat'):
                manifest.append(('chronological',variant,seed))
    for protocol, variant, seed in manifest:
        name = f'{args.city}_{protocol}_{variant}_seed{seed}'
        output = results / name
        if completed(output):
            continue
        if shutil.disk_usage(root).free < 350 * 1024**2:
            append_csv(queue,dict(time_utc=datetime.now(timezone.utc).isoformat(),run=name,
                       status='paused_low_disk',returncode='',message='Need 350 MiB free'))
            return 2
        command = [sys.executable,str(root/'run_experiment.py'),'--city',args.city,'--variant',variant,
                   '--seed',str(seed),'--split-seed','3','--protocol',protocol,
                   '--device',args.device,'--output',str(output)]
        if args.smoke:
            command.append('--smoke')
        append_csv(queue,dict(time_utc=datetime.now(timezone.utc).isoformat(),run=name,
                             status='started',returncode='',message=' '.join(command)))
        log = root / f'console_{args.city}_{"smoke" if args.smoke else "full"}.csv'
        with log.open('a',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream)
            if stream.tell()==0:
                writer.writerow(['time_utc','run','message'])
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                     text=True,bufsize=1)
            for line in process.stdout:
                writer.writerow([datetime.now(timezone.utc).isoformat(),name,line.rstrip()])
                stream.flush()
            code=process.wait()
        append_csv(queue,dict(time_utc=datetime.now(timezone.utc).isoformat(),run=name,
                             status='process_finished' if code==0 else 'failed',returncode=code,message=''))
        if code and args.smoke:
            return code
    if not args.smoke:
        with (root/'.analysis.lock').open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            analyzed=subprocess.run([sys.executable,str(root/'analyze_results.py'),
                                    '--results-dir',str(results)],capture_output=True,text=True)
            append_csv(root/'analysis_commands.csv',dict(time_utc=datetime.now(timezone.utc).isoformat(),
                       returncode=analyzed.returncode,message=analyzed.stdout+analyzed.stderr))
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--city',required=True,choices=['SH','ZZ'])
    p.add_argument('--device',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4])
    p.add_argument('--variants',nargs='+',default=['baseline','fusion_concat','fusion_late',
                   'template_paraphrase','template_keyvalue','gat','graph_lstm'])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--chronological',action='store_true')
    sys.exit(main(p.parse_args()))
