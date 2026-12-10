"""Load a frozen external event-feature cache for the unchanged forecast head.

The cache contract is deliberately small: daily [D,768], point [U,768], and
point_indices [D,N]. U is arbitrary; it need not reflect text deduplication.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _manifest_paths(cache_path, explicit_paths):
    if explicit_paths:
        return [Path(path).expanduser().resolve() for path in explicit_paths]
    return [path for path in (
        cache_path.parent / 'cache_manifest.json',
        cache_path.parent / 'feature_manifest.json',
        cache_path.parent / 'manifest.json',
    ) if path.is_file()]


def _validate_manifest(manifest, data, cache_sha, path):
    if not isinstance(manifest, dict):
        raise ValueError(f'{path}: expected a JSON object')
    expected = {
        'city': data['city'],
        'protocol': data['protocol'],
        'split_seed': data['split_seed'],
        'num_days': data['ds'].shape[0],
        'num_nodes': data['ds'].shape[1],
        'train_end': data['split_metadata']['train_target_end_exclusive'],
        'train_end_exclusive': data['split_metadata']['train_target_end_exclusive'],
        'train_target_end_exclusive': data['split_metadata']['train_target_end_exclusive'],
    }
    for key, reference in expected.items():
        if key in manifest and manifest[key] != reference:
            raise ValueError(f'{path}: {key}={manifest[key]!r} disagrees with loaded data {reference!r}')
    for key in ('feature_sha256', 'npz_sha256', 'cache_sha256'):
        if key in manifest and manifest[key] != cache_sha:
            raise ValueError(f'{path}: {key} does not match feature-cache bytes')
    if manifest.get('no_forecast_validation_or_test_labels_used') is False:
        raise ValueError(f'{path}: auxiliary fit used forbidden forecast validation/test labels')
    if manifest.get('status') in {'failed', 'running'}:
        raise ValueError(f'{path}: auxiliary fit is not complete')


def load_feature_cache(cache_path, data, manifest_paths=None):
    """Return validated float32 arrays and audit fields for a frozen encoder.

    Data alignment is verified by shape and optional provenance/date fields.
    External cache producers must maintain the original load_city day order.
    """
    cache_path = Path(cache_path).expanduser().resolve()
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    cache_sha = sha256_file(cache_path)
    days, nodes = data['ds'].shape[:2]
    with np.load(cache_path, allow_pickle=False) as archive:
        missing = {'daily', 'point', 'point_indices'} - set(archive.files)
        if missing:
            raise ValueError(f'{cache_path}: missing required arrays {sorted(missing)}')
        daily = archive['daily']
        point = archive['point']
        point_indices = archive['point_indices']
        if 'dates' in archive.files:
            expected_dates = data.get('dates')
            if expected_dates is None or not np.array_equal(archive['dates'].astype(str), expected_dates.astype(str)):
                raise ValueError(f'{cache_path}: dates disagree with loaded city data')
    if daily.shape != (days, 768):
        raise ValueError(f'{cache_path}: daily must have shape {(days, 768)}, got {daily.shape}')
    if point.ndim != 2 or point.shape[0] < 1 or point.shape[1] != 768:
        raise ValueError(f'{cache_path}: point must have shape [U,768] with U >= 1, got {point.shape}')
    if point_indices.shape != (days, nodes):
        raise ValueError(f'{cache_path}: point_indices must have shape {(days, nodes)}, got {point_indices.shape}')
    if not np.issubdtype(daily.dtype, np.floating) or not np.issubdtype(point.dtype, np.floating):
        raise TypeError('Feature arrays must have real floating-point dtype')
    if not np.issubdtype(point_indices.dtype, np.integer):
        raise TypeError('point_indices must contain integer indexes')
    if not np.isfinite(daily).all() or not np.isfinite(point).all():
        raise ValueError('Feature cache contains nonfinite values')
    if point_indices.min() < 0 or point_indices.max() >= len(point):
        raise ValueError('point_indices contain an out-of-range row')
    daily = daily.astype(np.float32, copy=False)
    point = point.astype(np.float32, copy=False)
    point_indices = point_indices.astype(np.int64, copy=False)
    if not np.isfinite(daily).all() or not np.isfinite(point).all():
        raise ValueError('Feature cache cannot be represented as finite float32 values')

    paths = _manifest_paths(cache_path, manifest_paths)
    audit = {
        'feature_cache_path': str(cache_path),
        'feature_cache_sha256': cache_sha,
        'feature_daily_shape': list(daily.shape),
        'feature_point_shape': list(point.shape),
        'feature_point_indices_shape': list(point_indices.shape),
        'feature_manifest_paths': [str(path) for path in paths],
        'feature_manifest_sha256': [],
        'feature_semantics': '',
        'auxiliary_checkpoint_sha256': '',
        'auxiliary_train_end_exclusive': '',
    }
    for path in paths:
        with path.open(encoding='utf-8') as stream:
            manifest = json.load(stream)
        _validate_manifest(manifest, data, cache_sha, path)
        audit['feature_manifest_sha256'].append(sha256_file(path))
        if 'feature_semantics' in manifest:
            audit['feature_semantics'] = manifest['feature_semantics']
        if 'checkpoint_sha256' in manifest:
            audit['auxiliary_checkpoint_sha256'] = manifest['checkpoint_sha256']
        for key in ('train_end_exclusive', 'train_target_end_exclusive', 'train_end'):
            if key in manifest:
                audit['auxiliary_train_end_exclusive'] = manifest[key]
    return {'daily': daily, 'point': point, 'point_indices': point_indices}, audit
