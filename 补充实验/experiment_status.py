"""Compact read-only progress snapshot."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    root=Path(__file__).parent/('smoke_results' if args.smoke else 'results')
    counts=Counter()
    active=[]
    for path in sorted(root.glob('*/status.csv')):
        state=rows(path)
        if not state:
            continue
        status=state[-1].get('status','unknown')
        counts[status]+=1
        if status in {'running','failed'}:
            history=rows(path.parent/'epochs.csv')
            if history:
                row=history[-1]
                active.append(f'{path.parent.name}: {status}; epoch={row.get("epoch")}; best={row.get("best_val_loss")}; epoch_seconds={row.get("seconds")}')
            else:
                active.append(f'{path.parent.name}: {status}; preprocessing')
            if status=='failed':
                active.append(state[-1].get('error','').splitlines()[-1])
    print(dict(counts))
    for line in active:
        print(line)
