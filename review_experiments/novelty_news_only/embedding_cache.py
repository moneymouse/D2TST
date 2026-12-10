"""Cache only the current frozen DeBERTa CLS computation, without training it.

NPZ files are disposable computational caches, not experimental results.
Observed token lengths and truncation counts are exported as CSV.
"""
import hashlib
import fcntl
import os
from pathlib import Path
import time

import numpy as np
import torch

from data_pipeline import make_templates
from csv_io import write_csv


def cache_features(data, template, cache_dir, device='cuda:0'):
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'{data["city"]}_{template}.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _cache_features(data, template, directory, device)


def _cache_features(data, template, cache_dir, device):
    from transformers import AutoTokenizer, AutoModel
    payload = make_templates(data, template)
    digest = hashlib.sha256()
    digest.update(b'current-frozen-deberta-cls-fp32-v1')
    digest.update(Path(__file__).read_bytes())
    reference = Path.home() / '.cache/huggingface/hub/models--microsoft--deberta-v3-small/refs/main'
    if reference.exists():
        digest.update(reference.read_bytes())
    for texts in (payload['daily_texts'], payload['unique_point_texts']):
        for text in texts:
            digest.update(text.encode('utf-8'))
            digest.update(b'\0')
    digest.update(payload['point_text_indices'].tobytes())
    key = f"{data['city']}_{template}_{digest.hexdigest()[:16]}"
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + '.npz')
    if path.exists():
        with np.load(path) as z:
            return {k: z[k].copy() for k in z.files}
    model_name = 'microsoft/deberta-v3-small'
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    print(f'Encoding {key}: {len(payload["unique_point_texts"])} unique station texts', flush=True)
    observations = []

    def encode(texts, max_length, batch_size, modality):
        result = []
        lengths = []
        begin = time.monotonic()
        with torch.inference_mode():
            for offset in range(0, len(texts), batch_size):
                chunk = texts[offset:offset + batch_size]
                token_lengths = tokenizer(chunk, truncation=False, padding=False, return_length=True)['length']
                lengths.extend(token_lengths)
                batch = tokenizer(chunk, truncation=True, max_length=max_length,
                                  padding='max_length', return_tensors='pt')
                encoded = model(input_ids=batch['input_ids'].to(device),
                                attention_mask=batch['attention_mask'].to(device)).last_hidden_state[:, 0, :]
                result.append(encoded.float().cpu().numpy())
        values = np.concatenate(result)
        if not np.isfinite(values).all():
            raise RuntimeError('Non-finite frozen encoder output')
        observations.append(dict(city=data['city'], template=template, modality=modality,
                                 texts=len(texts), max_length=max_length,
                                 mean_tokens=float(np.mean(lengths)), max_tokens=max(lengths),
                                 truncated_texts=sum(n > max_length for n in lengths),
                                 elapsed_seconds=time.monotonic() - begin,
                                 encoder=model_name, encoder_stage='frozen_pretrained_current_code'))
        return values

    features = {'daily': encode(payload['daily_texts'], 200, 16, 'daily'),
                'point': encode(payload['unique_point_texts'], 25, 128, 'unique_station'),
                'point_indices': payload['point_text_indices']}
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **features)
    temp.replace(path)
    write_csv(directory.parent / 'results' / 'preprocessing' / (key + '.csv'), observations)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return features
