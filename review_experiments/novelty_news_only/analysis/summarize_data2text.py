"""Aggregate completed evaluation outputs into the experiment summary table."""

import csv
import datetime
import json
import math
import os
import statistics
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
OLD = PROJECT / '补充实验' / 'results'
NEW = PROJECT / 'review_experiments' / 'novelty_news_only'
OUT = NEW / 'analysis' / 'Data2Text_summary.csv'
SEEDS = tuple(range(5))
SUCCESS = {'completed', 'reduced_budget_completed'}
METHODS = {
    'current': ('baseline', 'fusion_concat', 'fusion_late', 'template_keyvalue', 'template_paraphrase'),
    'chronological': ('baseline', 'fusion_concat', 'fusion_late', 'news_only'),
}
LABELS = {'baseline': '文本基线', 'fusion_concat': '拼接融合', 'fusion_late': '后期融合',
          'template_keyvalue': '键值文本', 'template_paraphrase': '改写模板', 'news_only': '仅新闻'}


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def status(directory):
    rows = read_csv(directory / 'status.csv')
    return rows[-1] if rows else {}


latest = {}
for city in ('SH', 'ZZ'):
    for row in read_csv(NEW / f'queue_{city}.csv'):
        latest[row['run']] = row

groups = {}
run_count = 0
new_completed = 0
for protocol, variants in METHODS.items():
    for variant in variants:
        for city in ('SH', 'ZZ'):
            records = {'demand': [], 'supply': []}
            recovered = []
            pending = []
            completed_seeds = []
            is_new = protocol == 'chronological' and variant in ('fusion_late', 'news_only')
            for seed in SEEDS:
                name = f'{city}_{protocol}_{variant}_seed{seed}'
                if is_new:
                    directory = NEW / 'results' / name
                    queue_status = latest.get(name, {}).get('status', 'queued')
                    run_status = status(directory)
                    if queue_status != 'completed' or run_status.get('status') not in SUCCESS:
                        pending.append((seed, queue_status))
                        continue
                else:
                    original = OLD / name
                    recovery = OLD / 'recovery' / name
                    directory = recovery if status(recovery).get('status') in SUCCESS else original
                    run_status = status(directory)
                    if run_status.get('status') not in SUCCESS:
                        raise RuntimeError(f'Expected completed legacy run is unavailable: {name}')

                task_rows = [row for row in read_csv(directory / 'metrics.csv')
                             if row.get('subset') == 'all' and row.get('task') in records]
                if len(task_rows) != 2 or {row['task'] for row in task_rows} != set(records):
                    raise RuntimeError(f'Expected two overall evaluation rows: {name}')
                for row in task_rows:
                    if (row['city'], row['variant'], row['protocol'], int(row['seed']), int(row['split_seed'])) != (city, variant, protocol, seed, 3):
                        raise RuntimeError(f'Metric metadata mismatch: {name}')
                    values = {metric: float(row[metric]) for metric in ('mae', 'rmse', 'smape')}
                    if not all(math.isfinite(value) for value in values.values()):
                        raise RuntimeError(f'Nonfinite evaluation metric: {name}')
                    records[row['task']].append({'seed': seed, **values})
                completed_seeds.append(seed)
                if run_status.get('recovered', '').lower() == 'true':
                    recovered.append((seed, run_status.get('trigger_epoch', '?')))
                run_count += 1
                new_completed += int(is_new)
            groups[(protocol, variant, city)] = {
                'records': records, 'seeds': completed_seeds, 'recovered': recovered, 'pending': pending,
            }


def formatted(group, task, metric):
    values = [record[metric] for record in group['records'][task]]
    if not values:
        return '待完成'
    mean = statistics.mean(values)
    if len(values) == 1:
        return f'{mean:.2f} ± NA'
    return f'{mean:.2f} ± {statistics.stdev(values):.2f}'


def notes(group, city):
    parts = []
    if group['recovered']:
        parts.append(city + '恢复：' + '、'.join(f'seed{seed}(epoch{epoch}非有限值早停)' for seed, epoch in group['recovered']))
    if group['pending']:
        state = {'started': '运行中', 'queued': '待运行', 'failed': '失败'}
        parts.append(city + '未完成：' + '、'.join(f'seed{seed}({state.get(value, value)})' for seed, value in group['pending']))
    return '；'.join(parts)


timestamp = datetime.datetime.now(datetime.timezone.utc).astimezone(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
headers = ['划分协议', '指标', '表示方式', '上海需求', '上海供给', '郑州需求', '郑州供给',
           '上海种子数', '郑州种子数', '上海种子', '郑州种子', '运行说明', '表征设置', '更新时间(北京时间)']
rows = []
for protocol, variants in METHODS.items():
    for metric in ('mae', 'rmse', 'smape'):
        for variant in variants:
            sh = groups[(protocol, variant, 'SH')]
            zz = groups[(protocol, variant, 'ZZ')]
            rows.append([
                protocol, 'sMAPE (%)' if metric == 'smape' else metric.upper(), LABELS[variant],
                formatted(sh, 'demand', metric), formatted(sh, 'supply', metric),
                formatted(zz, 'demand', metric), formatted(zz, 'supply', metric),
                len(sh['seeds']), len(zz['seeds']),
                ';'.join(map(str, sh['seeds'])), ';'.join(map(str, zz['seeds'])),
                '；'.join(filter(None, (notes(sh, '上海'), notes(zz, '郑州')))) or '正常完成',
                '冻结DeBERTa CLS；无天气；种子均值±样本标准差', timestamp,
            ])

assert len(rows) == 27
OUT.parent.mkdir(parents=True, exist_ok=True)
temporary = OUT.with_suffix('.csv.tmp')
with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(headers)
    writer.writerows(rows)
os.replace(temporary, OUT)
saved_rows = read_csv(OUT)
assert len(saved_rows) == len(rows)
for expected, saved in zip(rows, saved_rows):
    assert list(saved.values()) == [str(value) for value in expected]
print(json.dumps({'path': str(OUT), 'data_rows': len(saved_rows), 'legacy_completed_runs': run_count - new_completed,
                  'new_completed_runs': new_completed, 'new_intended_runs': 20, 'updated_china': timestamp}, ensure_ascii=False))
for row in saved_rows[:5]:
    print(','.join(row[key] for key in headers[:7]))
