"""Train the unchanged CachedEFR forecast model from an external feature cache.

The auxiliary encoder is already frozen when this runner starts. Never opens
or edits paper files. Results, configuration, epoch history and predictions
are CSV. The best forecast model is retained in RAM, not a large checkpoint.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import random
import sys
import time
import traceback

sys.dont_write_bytecode = True
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch

from csv_io import write_csv, append_csv, completed
from data_pipeline import load_city
from feature_cache import load_feature_cache
from model_variants import build_model, enable_fast_prediction


def now():
    return datetime.now(timezone.utc).isoformat()


def summarize(pred, true, selection=None):
    if selection is not None:
        pred, true = pred[selection], true[selection]
    pred, true = np.asarray(pred).reshape(-1), np.asarray(true).reshape(-1)
    if not len(true):
        return dict(mae='', rmse='', smape='', n=0, smape_n=0)
    error = pred.astype(np.float64) - true.astype(np.float64)
    valid = true != 0
    smape = 200 * np.abs(error[valid]) / (np.abs(pred[valid]) + np.abs(true[valid]))
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                smape=float(smape.mean()) if valid.any() else '', n=len(true), smape_n=int(valid.sum()))


def load_graphs(data, device):
    root = str(Path(data['args'].config).parents[1])
    sys.path.insert(0, root)
    try:
        from lib.graph_utils import multi_graph_construction
        data['args'].cuda = int(str(device).split(':')[-1]) if str(device).startswith('cuda') else 0
        return multi_graph_construction(data['args']).to(device)
    finally:
        sys.path.remove(root)


def export_label_diagnostics(data, destination):
    ds = data['ds'].astype(np.float64)
    norm = np.hypot(ds[..., 0], ds[..., 1])
    ratio = np.full(norm.shape, np.nan)
    np.divide(np.abs(ds[..., 0] - ds[..., 1]), norm, out=ratio, where=norm != 0)
    delta = ratio[1:] - ratio[:-1]
    rows = []
    for split, starts in data['splits'].items():
        days = np.unique((starts[:, None] + np.arange(data['args'].T)[None, :]).reshape(-1))
        days = days[days > 0]
        values = delta[days - 1].reshape(-1)
        finite = np.isfinite(values)
        for threshold in (-0.02, -0.01, 0.0, 0.01, 0.02):
            rows.append(dict(city=data['city'], protocol=data['protocol'], split_seed=data['split_seed'],
                             split=split, threshold=threshold, valid_labels=int(finite.sum()),
                             undefined_labels=int((~finite).sum()),
                             advantage=int((values[finite] <= threshold).sum()),
                             disadvantage=int((values[finite] > threshold).sum()),
                             analysis_type='real_data_label_distribution_only',
                             scope='unique_historical_input_days_no_auxiliary_model_training'))
    write_csv(destination, rows)


def main(args):
    if args.protocol != 'chronological':
        raise ValueError('Matched auxiliary-feature comparisons require --protocol chronological')
    if args.variant != 'baseline':
        raise ValueError('External feature caches require the unchanged baseline CachedEFR forecast architecture')
    root = Path(args.project_root).resolve()
    output = Path(args.output).resolve()
    if completed(output):
        if args.smoke:
            raise ValueError('Refusing to overwrite a completed full experiment with a smoke test')
        print('Already completed:', output, flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    status = output / 'status.csv'
    write_csv(status, [dict(status='running', time_utc=now(), error='',
                            recover_nonfinite_enabled=args.recover_nonfinite, recovered=False)])
    begin = time.monotonic()
    try:
        torch.set_num_threads(args.cpu_threads)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        data = load_city(root, args.city, args.split_seed, args.protocol)
        cfg = data['args']
        model_variant = 'baseline'
        template = 'external_feature_cache'
        feature, feature_audit = load_feature_cache(args.feature_cache, data, args.feature_manifest)
        # Re-seed immediately before forecast-model construction to keep
        # initialization and minibatch order matched across feature caches.
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model = build_model(root, cfg.num_nodes, cfg, model_variant).to(device)
        enable_fast_prediction(model)
        graph = load_graphs(data, device)
        from lib.utils import masked_MAE, masked_RMSE, masked_sMAPE
        mean = torch.as_tensor(data['mean'], device=device)
        std = torch.as_tensor(data['std'], device=device)
        truth = torch.as_tensor(data['ds'], device=device)
        inputs = (truth - mean) / std
        daily = torch.as_tensor(feature['daily'], device=device)
        point_table_bytes = int(feature['point'].nbytes)
        point_storage = args.point_table_device
        if point_storage == 'auto':
            point_storage = 'cpu' if device.type == 'cuda' and point_table_bytes >= 256 * 1024 * 1024 else 'model'
        point_device = torch.device('cpu') if point_storage == 'cpu' else device
        point_table = torch.as_tensor(feature['point'], device=point_device)
        point_indices = torch.as_tensor(feature['point_indices'], device=point_device)
        del feature
        in_offsets = torch.arange(cfg.T, device=device)
        out_offsets = torch.arange(cfg.T, cfg.T + cfg.l, device=device)
        batch_size = args.batch_size or cfg.batch_size
        max_epoch = args.max_epochs or cfg.max_epoch
        patience = cfg.early_stop_patience
        if args.smoke:
            max_epoch = 1
        splits = {k: np.array(v, copy=True) for k, v in data['splits'].items()}
        if args.smoke:
            splits = {k: v[:min(len(v), batch_size * 2)] for k, v in splits.items()}
        # Preserve the source launchers' complete-batch evaluation protocol.
        for k in ('val', 'test'):
            splits[k] = splits[k][:len(splits[k]) // batch_size * batch_size]
        if any(len(v) < batch_size for v in splits.values()):
            raise ValueError('Too few samples for a complete batch')
        write_csv(output / 'split_indices.csv', [dict(split=k, origin=int(o)) for k, v in splits.items() for o in v])
        metadata = dict(city=args.city, variant=args.variant, feature_branch=args.feature_branch,
                        seed=args.seed, split_seed=args.split_seed,
                        protocol=args.protocol, source_model_family='current_SH_TEE_architecture',
                        original_city_launcher=data['current_model_family'], template=template,
                        metric_smape='masked_true_nonzero_percent', evaluation_drop_last=True,
                        metric_aggregation='pooled_over_evaluated_elements',
                        exact_fast_prediction=True, diagnostic_attention='actual_transition',
                        max_epoch=max_epoch, early_stop_patience=patience, batch_size=batch_size,
                        learning_rate=cfg.learning_rate, encoder_stage='externally_fitted_then_frozen',
                        torch_version=torch.__version__, python=sys.version.split()[0],
                        device=str(device), cuda_version=torch.version.cuda,
                        source_model_sha256=model.supplement_metadata['source_sha256'],
                        trainable_parameters=model.supplement_metadata['trainable_parameters'],
                        smoke=args.smoke, recover_nonfinite_enabled=args.recover_nonfinite,
                        recovered=False, termination_kind='', termination_reason='',
                        trigger_phase='', trigger_epoch='', trigger_batch='', time_utc=now())
        metadata.update(feature_audit)
        metadata.update(feature_point_table_bytes=point_table_bytes,
                        feature_point_storage_device=str(point_device),
                        feature_point_storage_requested=args.point_table_device)
        metadata.update({'source_config_' + k: v for k, v in data['cfg'].items()})
        metadata.update({'supplement_sha256_' + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ('run_experiment.py', 'model_variants.py', 'data_pipeline.py',
                         'feature_cache.py', 'csv_io.py')})
        write_csv(output / 'configuration.csv', [dict(key=k, value=v) for k, v in metadata.items()])
        export_label_diagnostics(data, output / 'label_distribution.csv')

        def forward(origins):
            ix = torch.as_tensor(origins, dtype=torch.long, device=device)
            history = ix[:, None] + in_offsets
            target = truth[ix[:, None] + out_offsets]
            x = inputs[history]
            d = daily[history]
            if point_device.type == 'cpu' and device.type != 'cpu':
                history_cpu = torch.as_tensor(origins, dtype=torch.long)[:, None] + torch.arange(cfg.T)
                p = point_table[point_indices[history_cpu]].to(device)
            else:
                p = point_table[point_indices[history]]
            results = model(adj=graph, inputs_d=x[..., 0:1], inputs_s=x[..., 1:2],
                            inputs_outbreak=x[..., 0:1], with_or_without_interaction='with_interaction',
                            with_or_without_event='with_event', daily_EFR=d, point_EFR=p,
                            daily_EFR_mask=torch.ones(d.shape[:-1], device=device),
                            point_EFR_mask=torch.ones(p.shape[:-1], device=device))
            pred = torch.cat(results[:2], dim=-1) * std + mean
            return pred, target

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-8)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.lr_decay_steps, gamma=cfg.lr_decay_rate)
        best_value = float('inf')
        best_state = None
        best_epoch = -1
        recovery = None
        randomizer = np.random.default_rng(args.seed)
        history_path = output / 'epochs.csv'
        if history_path.exists():
            history_path.unlink()
        training_begin = time.monotonic()
        for epoch in range(max_epoch):
            epoch_begin = time.monotonic()
            model.train()
            order = randomizer.permutation(splits['train'])
            train_losses = []
            for offset in range(0, len(order) - batch_size + 1, batch_size):
                batch_number = offset // batch_size + 1
                optimizer.zero_grad(set_to_none=True)
                pred, target = forward(order[offset:offset + batch_size])
                component = (pred - target).abs().mean(dim=(0, 1, 2))
                loss = cfg.loss_d_weight * component[0] + cfg.loss_s_weight * component[1]
                if not torch.isfinite(loss):
                    if args.recover_nonfinite and best_state is not None:
                        recovery = dict(phase='train', epoch=epoch + 1, batch=batch_number,
                                        reason='nonfinite_training_loss')
                        break
                    raise RuntimeError(f'Non-finite training loss at epoch {epoch + 1}')
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # The source's clipping call does not reject NaN/Inf gradients.
                # Check only in the opt-in recovery mode, before Adam can write
                # them into the parameters and optimizer state.
                if args.recover_nonfinite and not torch.isfinite(grad_norm):
                    if best_state is None:
                        raise RuntimeError(f'Non-finite gradient norm at epoch {epoch + 1}, batch {batch_number}; no finite validation checkpoint')
                    recovery = dict(phase='train', epoch=epoch + 1, batch=batch_number,
                                    reason='nonfinite_gradient_norm')
                    break
                optimizer.step()
                train_losses.append(float(loss.detach()))
            if recovery is not None:
                break
            scheduler.step()
            model.eval()
            valid_losses = []
            with torch.no_grad():
                for offset in range(0, len(splits['val']), batch_size):
                    batch_number = offset // batch_size + 1
                    pred, target = forward(splits['val'][offset:offset + batch_size])
                    component = (pred - target).abs().mean(dim=(0, 1, 2))
                    loss = cfg.loss_d_weight * component[0] + cfg.loss_s_weight * component[1]
                    if args.recover_nonfinite and not torch.isfinite(loss):
                        if best_state is None:
                            raise RuntimeError(f'Non-finite validation loss at epoch {epoch + 1}, batch {batch_number}; no finite validation checkpoint')
                        recovery = dict(phase='validation', epoch=epoch + 1, batch=batch_number,
                                        reason='nonfinite_validation_loss')
                        break
                    valid_losses.append(float(loss))
            if recovery is not None:
                break
            value = float(np.mean(valid_losses))
            if not np.isfinite(value):
                if args.recover_nonfinite and best_state is not None:
                    recovery = dict(phase='validation_aggregate', epoch=epoch + 1,
                                    batch=len(valid_losses), reason='nonfinite_mean_validation_loss')
                    break
                raise RuntimeError('Non-finite validation loss')
            if value < best_value:
                best_value, best_epoch = value, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = dict(epoch=epoch + 1, train_loss=float(np.mean(train_losses)), val_loss=value,
                       best_val_loss=best_value, best_epoch=best_epoch + 1,
                       learning_rate=optimizer.param_groups[0]['lr'], seconds=time.monotonic() - epoch_begin)
            append_csv(history_path, row)
            print(f"{args.city} {args.variant} seed={args.seed} epoch={epoch+1} val={value:.6f} best={best_value:.6f}", flush=True)
            if cfg.early_stop and epoch - best_epoch >= patience:
                break
        training_seconds = time.monotonic() - training_begin
        if best_state is None:
            raise RuntimeError('Training produced no usable model')
        termination = dict(recovered=recovery is not None,
                           termination_kind='nonfinite_early_stop' if recovery else 'normal',
                           termination_reason=recovery['reason'] if recovery else '',
                           trigger_phase=recovery['phase'] if recovery else '',
                           trigger_epoch=recovery['epoch'] if recovery else '',
                           trigger_batch=recovery['batch'] if recovery else '')
        metadata.update(termination)
        write_csv(output / 'configuration.csv', [dict(key=k, value=v) for k, v in metadata.items()])
        write_csv(output / 'termination.csv', [dict(termination,
            city=args.city, variant=args.variant, seed=args.seed, protocol=args.protocol,
            best_epoch=best_epoch + 1, last_completed_epoch=epoch if recovery else epoch + 1,
            recover_nonfinite_enabled=args.recover_nonfinite)])
        model.load_state_dict(best_state)
        del best_state
        model.eval()
        predictions, targets = [], []
        legacy_batches = {'demand': [], 'supply': []}
        gates = []
        origins_for_gate = []

        def capture_gate(module, inputs_):
            gates.append(torch.sigmoid(inputs_[0]).detach().mean(dim=-1).cpu().numpy())

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        inference_begin = time.monotonic()
        with torch.no_grad():
            for offset in range(0, len(splits['test']), batch_size):
                forward(splits['test'][offset:offset + batch_size])
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        inference_seconds = time.monotonic() - inference_begin
        hook = model.egia.register_forward_pre_hook(capture_gate)
        diagnostic_inference_begin = time.monotonic()
        with torch.no_grad():
            for offset in range(0, len(splits['test']), batch_size):
                batch_origins = splits['test'][offset:offset + batch_size]
                p, y = forward(batch_origins)
                for channel, task in enumerate(('demand','supply')):
                    pp, yy = p[...,channel:channel+1].contiguous(), y[...,channel:channel+1].contiguous()
                    legacy_batches[task].append((float(masked_MAE(pp,yy)),
                         float(masked_RMSE(pp,yy)),float(masked_sMAPE(pp,yy,mask_value=0))))
                predictions.append(p.cpu().numpy())
                targets.append(y.cpu().numpy())
                origins_for_gate.extend([batch_origins] * cfg.T)
        hook.remove()
        diagnostic_inference_seconds = time.monotonic() - diagnostic_inference_begin
        pred = np.concatenate(predictions)
        true = np.concatenate(targets)
        if not np.isfinite(pred).all():
            raise RuntimeError('Non-finite predictions')
        base = {k: metadata[k] for k in ('city', 'variant', 'feature_branch',
                                          'feature_cache_sha256', 'seed', 'split_seed', 'protocol')}
        base.update(termination)
        legacy_rows = []
        for task, observations in legacy_batches.items():
            mean_metrics = np.mean(np.asarray(observations,dtype=np.float32),axis=0)
            valid_smape = bool(np.isfinite(mean_metrics[2]))
            legacy_rows.append(dict(base,task=task,mae=float(mean_metrics[0]),rmse=float(mean_metrics[1]),
                smape=float(100*mean_metrics[2]) if valid_smape else '',
                smape_fraction=float(mean_metrics[2]) if valid_smape else '',
                n=int(true[...,0].size),batches=len(observations),
                aggregation='mean_of_complete_batch_metrics',
                metric_status='ok' if valid_smape else 'undefined_masked_smape'))
        write_csv(output/'legacy_current_metrics.csv',legacy_rows)
        test_days = splits['test'][:, None] + np.arange(cfg.T, cfg.T + cfg.l)
        out = data['outbreak'][test_days]
        risk = data['risk_numeric'][test_days]
        periodic = np.broadcast_to((data['festival'][test_days, 6] == 1)[..., None], out.shape)
        emergent = (out > 0) | (risk > 0)
        activity = data['ds'][..., 0] + data['ds'][..., 1]
        train_days = np.unique((splits['train'][:, None] + np.arange(cfg.T)).reshape(-1))
        positive_activity = activity[train_days][activity[train_days] > 0]
        low_limit = float(np.quantile(positive_activity, .1)) if len(positive_activity) else 0.
        target_activity = true[..., 0] + true[..., 1]
        subsets = {'all': None, 'emergent': emergent, 'periodic_shopping': periodic,
                   'no_recorded_emergent_or_shopping': ~emergent & ~periodic,
                   'zero_demand_and_supply': target_activity == 0,
                   'low_positive_activity': (target_activity > 0) & (target_activity <= low_limit)}
        if data['abnormal_news_count'] is not None:
            related_news = np.broadcast_to((data['abnormal_news_count'][test_days] > 0)[..., None], out.shape)
            subsets['no_recorded_emergent_shopping_or_related_news'] = ~emergent & ~periodic & ~related_news
        rows = []
        origin_rows = []
        for channel, task in enumerate(('demand', 'supply')):
            for subset, mask in subsets.items():
                rows.append(dict(base, task=task, subset=subset, **summarize(pred[..., channel], true[..., channel], mask),
                                 low_activity_threshold=low_limit, best_epoch=best_epoch+1,
                                 preprocessing_seconds=training_begin-begin,
                                 training_seconds=training_seconds, inference_seconds=inference_seconds,
                                 diagnostic_inference_seconds=diagnostic_inference_seconds))
            for i, origin in enumerate(splits['test']):
                values = summarize(pred[i, ..., channel], true[i, ..., channel])
                origin_rows.append(dict(base, origin=int(origin), task=task, mae=values['mae'],
                                        mse=values['rmse'] ** 2, smape=values['smape'],
                                        n=values['n'], smape_n=values['smape_n']))
        write_csv(output / 'metrics.csv', rows)
        write_csv(output / 'per_origin_errors.csv', origin_rows)
        write_csv(output / 'horizon_metrics.csv', [dict(base, task=t, horizon=h+1,
                   **summarize(pred[:, h, :, c], true[:, h, :, c]))
                   for c, t in enumerate(('demand', 'supply')) for h in range(cfg.l)])
        if args.save_predictions:
            with (output / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as stream:
                writer = csv.writer(stream)
                writer.writerow(['origin','target_day','horizon','node','demand_true','demand_pred','supply_true','supply_pred'])
                for i, origin in enumerate(splits['test']):
                    for h in range(cfg.l):
                        writer.writerows((int(origin),int(origin)+cfg.T+h,h+1,n,
                            float(true[i,h,n,0]),float(pred[i,h,n,0]),float(true[i,h,n,1]),float(pred[i,h,n,1]))
                            for n in range(cfg.num_nodes))
        graph_rows = []
        risk_total = data['risk_numeric'][np.unique(test_days)].sum(axis=0)
        outbreak_total = data['outbreak'][np.unique(test_days)].sum(axis=0)
        volume = data['ds'][np.unique(test_days)].sum(axis=(0,2))
        for name, module in model.named_modules():
            if not hasattr(module, 'full_node_embeddings') or '_inter.' in name:
                continue
            embedding = module.full_node_embeddings.detach()
            learned = torch.softmax(torch.relu(embedding @ embedding.T), dim=1).cpu().numpy()
            np.fill_diagonal(learned, 0)
            incoming = learned.sum(axis=0)
            for node, score in enumerate(incoming):
                graph_rows.append(dict(base, branch=name, node=node, score=float(score),
                                       risk_total=float(risk_total[node]), outbreak_total=float(outbreak_total[node]),
                                       volume=float(volume[node]),
                                       score_definition='column_sum_of_row_softmax_adaptive_graph_without_self_loops',
                                       reference_scope='unique_test_target_days_posthoc'))
        write_csv(output / 'graph_nodes.csv', graph_rows)
        gate_rows = []
        for j, (gate, origin_batch) in enumerate(zip(gates, origins_for_gate)):
            step = j % cfg.T
            for i, origin in enumerate(origin_batch):
                day = int(origin) + step
                event_mask = (data['outbreak'][day] > 0) | (data['risk_numeric'][day] > 0)
                macro_event = bool(data['festival'][day,6] == 1)
                if data['abnormal_news_count'] is not None:
                    macro_event = macro_event or bool(data['abnormal_news_count'][day] > 0)
                for group, selected in [('all', np.ones(cfg.num_nodes, dtype=bool)),
                                        ('emergent', event_mask), ('no_emergent', ~event_mask),
                                        ('no_recorded_event', ~event_mask & ~np.full(cfg.num_nodes, macro_event))]:
                    observed = gate[i, selected]
                    gate_rows.append(dict(base, origin=int(origin), history_step=step+1, day=day,
                                          group=group, nodes=int(selected.sum()),
                                          gate_mean=float(observed.mean()) if len(observed) else '',
                                          gate_min=float(observed.min()) if len(observed) else '',
                                          gate_max=float(observed.max()) if len(observed) else '',
                                          shopping=int(data['festival'][day,6] == 1)))
        write_csv(output / 'gate_observations.csv', gate_rows)
        final_status = 'smoke_completed' if args.smoke else ('reduced_budget_completed' if max_epoch != cfg.max_epoch else 'completed')
        write_csv(status, [dict(status=final_status, time_utc=now(),
                                error='', elapsed_seconds=time.monotonic()-begin, best_epoch=best_epoch+1,
                                recover_nonfinite_enabled=args.recover_nonfinite, **termination)])
    except Exception:
        error = traceback.format_exc()
        write_csv(status, [dict(status='failed', time_utc=now(), error=error,
                                recover_nonfinite_enabled=args.recover_nonfinite, recovered=False)])
        print(error, flush=True)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project-root', default=str(Path(__file__).resolve().parent.parent.parent))
    p.add_argument('--city', choices=['SH','ZZ'], required=True)
    p.add_argument('--variant', default='baseline', choices=['baseline'])
    p.add_argument('--feature-cache', required=True, help='Frozen event feature NPZ with daily, point and point_indices')
    p.add_argument('--feature-manifest', action='append', help='Optional JSON provenance; repeat to attach multiple manifests')
    p.add_argument('--feature-branch', default='external_cache', help='Branch label written to all result rows')
    p.add_argument('--point-table-device', choices=['auto', 'model', 'cpu'], default='auto',
                   help='Store lookup table on model device, CPU, or auto-select CPU for tables >= 256 MiB')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split-seed', type=int, default=3)
    p.add_argument('--protocol', choices=['chronological'], default='chronological')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--save-predictions', action='store_true')
    p.add_argument('--recover-nonfinite', action='store_true',
                   help='On the first non-finite loss or gradient, restore the prior finite validation-best state and export the test result')
    p.add_argument('--max-epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--cpu-threads', type=int, default=4)
    main(p.parse_args())
