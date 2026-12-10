"""Isolated auxiliary [MASK] trend training and feature-cache CLI.

This is a prospective pilot using the currently available chronological
training block. It does not reconstruct the paper's separate 2020 dataset.
No forecast validation/test demand or supply is used to fit this encoder.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from trend_core import auxiliary_date_split, example_index, masked_texts, trend_labels


HERE = Path(__file__).resolve().parent
PIPELINE_FILE = HERE.parent / "novelty_news_only" / "data_pipeline.py"
DEFAULT_ROOT = HERE.parents[1]
MODEL_NAME = "microsoft/deberta-v3-small"


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_pipeline():
    spec = importlib.util.spec_from_file_location("novelty_input_pipeline_for_trend", PIPELINE_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import source input pipeline: {PIPELINE_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_events(project_root, city):
    """Load current event inputs; demand/supply is deliberately not loaded."""
    pipeline = source_pipeline()
    args = pipeline.read_config(project_root, city)
    days, nodes = int(args.total_seq_len), int(args.num_nodes)
    outbreak_disk = np.load(args.outbreak_path)
    risk_disk = np.load(args.risk_path)
    if outbreak_disk.shape != (nodes, days) or risk_disk.shape != (nodes, days):
        raise ValueError("Outbreak/risk files must have shape [stations,dates]")
    festival = np.load(args.festival_path)
    if festival.ndim != 2 or festival.shape[0] != days or festival.shape[1] < 7:
        raise ValueError("Festival file must have shape [dates,at least 7 fields]")
    news_disk = np.load(args.news_path, allow_pickle=True)
    if news_disk.ndim != 3 or news_disk.shape[0] != days or news_disk.shape[2] < 1:
        raise ValueError("News file must have shape [dates,slots,fields]")
    news = news_disk[:, :, 0].copy()
    news[news == None] = ""  # noqa: E711 -- match existing loader's None handling
    if any(not isinstance(value, str) for value in news.flat):
        raise ValueError("News titles must be strings or None")
    events = {
        "news": news,
        "festival": festival,
        "outbreak": outbreak_disk.T.copy(),
        "risk": risk_disk.T.copy(),
    }
    template = pipeline.make_templates(events, "current")
    if np.asarray(template["point_text_indices"]).shape != (days, nodes):
        raise ValueError("Station template indices must have shape [dates,stations]")
    return args, template


def load_training_counts(args):
    """Memory-map the matrix and materialize only dates before train_end."""
    days, nodes = int(args.total_seq_len), int(args.num_nodes)
    train_end = int(days * float(args.train_ratio))
    if train_end < 4 or train_end >= days:
        raise ValueError("Invalid chronological train-date cutoff")
    disk = np.load(args.ds_path, mmap_mode="r")
    if disk.shape != (2, nodes, days):
        raise ValueError("Demand/supply file must have shape [2,stations,dates]")
    counts = np.asarray(disk[:, :, :train_end], dtype=np.float64).transpose(2, 1, 0).copy()
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Training demand/supply counts must be finite and nonnegative")
    return counts, train_end


def source_hashes(args):
    paths = {
        "config": args.config,
        "outbreak": args.outbreak_path,
        "risk": args.risk_path,
        "festival": args.festival_path,
        "news": args.news_path,
        "template_pipeline": PIPELINE_FILE,
        "trend_core": HERE / "trend_core.py",
        "run_trend_mask": HERE / "run_trend_mask.py",
    }
    result = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()}
    # Hash only the permitted historical slice, never read later demand/supply
    # values as part of provenance or auxiliary training.
    train_end = int(int(args.total_seq_len) * float(args.train_ratio))
    disk = np.load(args.ds_path, mmap_mode="r")
    expected = (2, int(args.num_nodes), int(args.total_seq_len))
    if disk.shape != expected:
        raise ValueError(f"Demand/supply file shape {disk.shape} != {expected}")
    result["demand_supply_training_slice"] = {
        "path": str(args.ds_path), "date_end_exclusive": train_end,
        "sha256": hashlib.sha256(np.asarray(disk[:, :, :train_end]).tobytes()).hexdigest(),
    }
    return result


def template_digest(template):
    digest = hashlib.sha256()
    for name in ("daily_texts", "unique_point_texts"):
        for value in template[name]:
            digest.update(value.encode("utf-8"))
            digest.update(b"\0")
    digest.update(np.asarray(template["point_text_indices"], dtype=np.int64).tobytes())
    return digest.hexdigest()


def labels_and_rows(args, holdout_fraction):
    counts, train_end = load_training_counts(args)
    macro, station = trend_labels(counts)
    train_days, holdout_days = auxiliary_date_split(train_end, holdout_fraction)
    train_rows = example_index(macro, station, train_days)
    holdout_rows = example_index(macro, station, holdout_days)
    if not train_rows or not holdout_rows:
        raise ValueError("Auxiliary train and holdout must each contain valid labels")
    return macro, station, train_days, holdout_days, train_rows, holdout_rows, train_end


def row_summary(rows):
    result = {}
    for modality in ("macro", "station"):
        selected = [r for r in rows if r[0] == modality]
        result[modality] = {
            "total": len(selected),
            "advantage": sum(r[3] == 0 for r in selected),
            "disadvantage": sum(r[3] == 1 for r in selected),
        }
    return result


class IndexedTextRows(Dataset):
    def __init__(self, rows, daily, point, point_indices):
        self.rows = rows
        self.daily = daily
        self.point = point
        self.point_indices = point_indices

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        modality, day, station, label = self.rows[index]
        text = self.daily[day] if modality == "macro" else self.point[self.point_indices[day, station]]
        return text, label, modality


def make_collate(tokenizer, macro_max_tokens, station_max_tokens):
    mask_id = tokenizer.mask_token_id
    if mask_id is None:
        raise ValueError("Tokenizer has no mask_token_id")

    def collate(rows):
        texts, labels, modalities = zip(*rows)
        # Tokenize each modality with its own fixed limit before padding a
        # mixed batch. Otherwise station truncation would depend on whether
        # a macro row happened to land in the same shuffled minibatch.
        encoded = [tokenizer(text, truncation=True,
                             max_length=macro_max_tokens if modality == "macro" else station_max_tokens)
                   for text, modality in zip(texts, modalities)]
        batch = tokenizer.pad(encoded, padding=True, return_tensors="pt")
        counts = (batch["input_ids"] == mask_id).sum(dim=1)
        if not torch.all(counts == 1):
            raise ValueError("Each tokenized event text must contain exactly one [MASK]")
        return batch, torch.tensor(labels, dtype=torch.long), modalities

    return collate


class SharedMaskedTrendEncoder(nn.Module):
    def __init__(self, encoder, mask_token_id):
        super().__init__()
        self.encoder = encoder
        self.mask_token_id = int(mask_token_id)
        self.trend_head = nn.Linear(int(encoder.config.hidden_size), 2)

    def mask_hidden(self, batch):
        positions = batch["input_ids"] == self.mask_token_id
        if not torch.all(positions.sum(dim=1) == 1):
            raise ValueError("Exactly one untruncated mask token is required per text")
        hidden = self.encoder(input_ids=batch["input_ids"],
                              attention_mask=batch["attention_mask"]).last_hidden_state
        return hidden[positions]

    def forward(self, batch):
        return self.trend_head(self.mask_hidden(batch))


def evaluate(model, loader, device):
    model.eval()
    totals = {name: {"loss": 0.0, "correct": 0, "n": 0}
              for name in ("all", "macro", "station")}
    with torch.inference_mode():
        for batch, labels, modalities in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = labels.to(device)
            logits = model(batch)
            losses = F.cross_entropy(logits, labels, reduction="none").cpu().numpy()
            correct = (logits.argmax(dim=1) == labels).cpu().numpy()
            for index, modality in enumerate(modalities):
                for name in ("all", modality):
                    totals[name]["loss"] += float(losses[index])
                    totals[name]["correct"] += int(correct[index])
                    totals[name]["n"] += 1
    return {name: {"ce": item["loss"] / item["n"] if item["n"] else None,
                   "accuracy": item["correct"] / item["n"] if item["n"] else None,
                   "n": item["n"]}
            for name, item in totals.items()}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_best(model, tokenizer, checkpoint):
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(checkpoint, safe_serialization=False)
    tokenizer.save_pretrained(checkpoint)
    weight = model.trend_head.weight.detach().cpu().numpy()
    bias = model.trend_head.bias.detach().cpu().numpy()
    with (checkpoint / "trend_head.npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, weight=weight, bias=bias)
    (checkpoint / "trend_head.npz.tmp").replace(checkpoint / "trend_head.npz")


def train_command(cli):
    if cli.max_epochs < 1 or cli.batch_size < 1 or cli.patience < 1:
        raise ValueError("Epochs, batch size, and patience must be positive")
    if cli.learning_rate <= 0 or cli.macro_max_tokens < 8 or cli.station_max_tokens < 8:
        raise ValueError("Invalid learning rate or token limits")
    output = Path(cli.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed_all(cli.seed)
    args, template = load_events(cli.project_root, cli.city)
    macro, station, train_days, holdout_days, train_rows, holdout_rows, train_end = labels_and_rows(
        args, cli.holdout_fraction)
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cli.model_name, local_files_only=not cli.allow_download)
    if tokenizer.mask_token is None or tokenizer.mask_token_id is None:
        raise ValueError("Base model tokenizer must provide a [MASK] token")
    daily, point, point_indices = masked_texts(template, tokenizer.mask_token)
    train_ds = IndexedTextRows(train_rows, daily, point, point_indices)
    holdout_ds = IndexedTextRows(holdout_rows, daily, point, point_indices)
    collate = make_collate(tokenizer, cli.macro_max_tokens, cli.station_max_tokens)
    generator = torch.Generator().manual_seed(cli.seed)
    train_loader = DataLoader(train_ds, batch_size=cli.batch_size, shuffle=True,
                              generator=generator, num_workers=0, collate_fn=collate)
    holdout_loader = DataLoader(holdout_ds, batch_size=cli.batch_size, shuffle=False,
                                num_workers=0, collate_fn=collate)
    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    encoder = AutoModel.from_pretrained(cli.model_name, local_files_only=not cli.allow_download)
    if int(encoder.config.hidden_size) != 768:
        raise ValueError("The downstream CachedEFR interface requires a 768-dimensional DeBERTa encoder")
    model = SharedMaskedTrendEncoder(encoder, tokenizer.mask_token_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cli.learning_rate, weight_decay=cli.weight_decay)
    hashes = source_hashes(args)
    manifest = {
        "status": "training", "created_utc": now_utc(), "pilot_kind": "chronological_training_block_trend_mask",
        "not_paper_2020_finetuning": True, "city": cli.city, "project_root": str(Path(cli.project_root).resolve()),
        "forecast_split": "chronological target-date blocks", "train_end_exclusive": train_end,
        "protocol": "chronological", "split_seed": 3,
        "num_days": int(args.total_seq_len), "num_nodes": int(args.num_nodes),
        "aux_train_date_indices": [int(train_days[0]), int(train_days[-1])],
        "aux_holdout_date_indices": [int(holdout_days[0]), int(holdout_days[-1])],
        "aux_holdout_fraction": cli.holdout_fraction,
        "label_definition": "R=abs(d-s)/hypot(d,s); (0,0) undefined; 0 Advantage if delta<=0; 1 Disadvantage if delta>0; previous date required",
        "macro_label": "city totals across stations before ratio", "station_label": "station daily counts",
        "train_rows": row_summary(train_rows), "holdout_rows": row_summary(holdout_rows),
        "model_name": cli.model_name, "shared_encoder": True, "head": "two-class linear head on final [MASK] hidden state",
        "base_event_template": "novelty_news_only/data_pipeline.py make_templates(current)",
        "mask_preambles": {"macro": "今日的[MASK]信息：", "station": "该站点的[MASK]信息："},
        "template_sha256": template_digest(template), "source_hashes": hashes,
        "seed": cli.seed, "max_epochs": cli.max_epochs, "patience": cli.patience,
        "learning_rate": cli.learning_rate, "weight_decay": cli.weight_decay,
        "batch_size": cli.batch_size, "macro_max_tokens": cli.macro_max_tokens,
        "station_max_tokens": cli.station_max_tokens,
        "checkpoint_metric": "overall auxiliary holdout cross entropy", "device": str(device),
        "limitations": ["Current event files omit the paper's weather text fields.",
                        "This uses the available chronological training block, not a separate 2020 fine-tuning corpus.",
                        "The binary head is MLM-like but is not a full-vocabulary MLM head.",
                        "Repeated identical station texts can carry different trend labels."],
    }
    atomic_json(output / "manifest.json", manifest)
    best_ce = float("inf")
    best_epoch = None
    stale = 0
    with (output / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_ce", "holdout_ce", "holdout_accuracy",
                                                        "holdout_macro_ce", "holdout_macro_accuracy",
                                                        "holdout_station_ce", "holdout_station_accuracy",
                                                        "is_best"])
        writer.writeheader()
        for epoch in range(1, cli.max_epochs + 1):
            model.train()
            sum_ce, n = 0.0, 0
            for batch, labels, _ in train_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(batch), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sum_ce += float(loss.detach()) * len(labels)
                n += len(labels)
            scores = evaluate(model, holdout_loader, device)
            val_ce = scores["all"]["ce"]
            if val_ce is None or not np.isfinite(val_ce):
                raise RuntimeError("Auxiliary holdout cross entropy is invalid")
            improved = val_ce < best_ce
            if improved:
                best_ce, best_epoch, stale = val_ce, epoch, 0
                save_best(model, tokenizer, output / "checkpoint")
            else:
                stale += 1
            writer.writerow({"epoch": epoch, "train_ce": sum_ce / n,
                             "holdout_ce": val_ce, "holdout_accuracy": scores["all"]["accuracy"],
                             "holdout_macro_ce": scores["macro"]["ce"],
                             "holdout_macro_accuracy": scores["macro"]["accuracy"],
                             "holdout_station_ce": scores["station"]["ce"],
                             "holdout_station_accuracy": scores["station"]["accuracy"],
                             "is_best": int(improved)})
            stream.flush()
            print(f"epoch {epoch}: train CE={sum_ce/n:.5f}, holdout CE={val_ce:.5f}, best={best_epoch}", flush=True)
            if stale >= cli.patience:
                break
    manifest.update(status="trained", finished_utc=now_utc(), best_epoch=best_epoch,
                    best_holdout_ce=best_ce,
                    checkpoint_sha256={name: sha256_file(output / "checkpoint" / name)
                                       for name in ("pytorch_model.bin", "trend_head.npz")})
    atomic_json(output / "manifest.json", manifest)
    print(f"Trained checkpoint: {output / 'checkpoint'}")


def encode_texts(model, tokenizer, texts, max_tokens, batch_size, device):
    output = []
    truncated = 0
    maximum_tokens = 0
    model.eval()
    with torch.inference_mode():
        for begin in range(0, len(texts), batch_size):
            chunk = texts[begin:begin + batch_size]
            lengths = tokenizer(chunk, truncation=False, padding=False, return_length=True)["length"]
            maximum_tokens = max(maximum_tokens, max(lengths))
            truncated += sum(length > max_tokens for length in lengths)
            batch = tokenizer(chunk, padding=True, truncation=True,
                              max_length=max_tokens, return_tensors="pt")
            batch = {key: value.to(device) for key, value in batch.items()}
            output.append(model.mask_hidden(batch).float().cpu().numpy())
    values = np.concatenate(output).astype(np.float32)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite cached [MASK] states")
    return values, {"texts": len(texts), "truncated_texts": truncated,
                    "max_untruncated_tokens": maximum_tokens, "max_tokens": max_tokens}


def cache_command(cli):
    output = Path(cli.output).expanduser().resolve()
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "trained":
        raise ValueError("A completed auxiliary checkpoint is required")
    cache_path = output / "features.npz"
    if cache_path.exists():
        raise FileExistsError(cache_path)
    args, template = load_events(cli.project_root, cli.city)
    if cli.city != manifest["city"] or template_digest(template) != manifest["template_sha256"]:
        raise ValueError("City/event template does not match the trained checkpoint")
    current_hashes = source_hashes(args)
    if current_hashes != manifest["source_hashes"]:
        raise ValueError("Config or source data changed since auxiliary training")
    checkpoint = output / "checkpoint"
    for name, expected in manifest["checkpoint_sha256"].items():
        if sha256_file(checkpoint / name) != expected:
            raise ValueError(f"Checkpoint file changed: {name}")
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    encoder = AutoModel.from_pretrained(checkpoint, local_files_only=True)
    model = SharedMaskedTrendEncoder(encoder, tokenizer.mask_token_id)
    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    model.to(device).eval()
    daily, point, point_indices = masked_texts(template, tokenizer.mask_token)
    macro_features, macro_info = encode_texts(model, tokenizer, daily, manifest["macro_max_tokens"],
                                              cli.batch_size, device)
    point_features, station_info = encode_texts(model, tokenizer, point, manifest["station_max_tokens"],
                                                cli.batch_size, device)
    if macro_features.shape[1] != 768 or point_features.shape[1] != 768:
        raise RuntimeError("The downstream CachedEFR interface requires 768-dimensional features")
    temp = output / "features.npz.tmp"
    with temp.open("wb") as stream:
        np.savez_compressed(stream, daily=macro_features, point=point_features,
                            point_indices=point_indices)
    temp.replace(cache_path)
    cache_manifest = {
        "created_utc": now_utc(), "city": cli.city, "checkpoint_dir": str(checkpoint),
        "protocol": "chronological", "split_seed": 3,
        "num_days": len(daily), "num_nodes": int(point_indices.shape[1]),
        "train_target_end_exclusive": int(manifest["train_end_exclusive"]),
        "checkpoint_sha256": manifest["checkpoint_sha256"], "template_sha256": manifest["template_sha256"],
        "feature_sha256": sha256_file(cache_path), "feature_file": str(cache_path),
        "daily_shape": list(macro_features.shape), "point_shape": list(point_features.shape),
        "point_indices_shape": list(point_indices.shape), "macro_tokenization": macro_info,
        "station_tokenization": station_info,
        "feature_semantics": "last hidden state at the sole [MASK] token, frozen best auxiliary checkpoint",
        "downstream_interface": ["daily", "point", "point_indices"],
        "no_forecast_validation_or_test_labels_used": True,
    }
    atomic_json(output / "cache_manifest.json", cache_manifest)
    print(f"Saved feature cache: {cache_path}")


def audit_command(cli):
    args, template = load_events(cli.project_root, cli.city)
    macro, station, train_days, holdout_days, train_rows, holdout_rows, train_end = labels_and_rows(
        args, cli.holdout_fraction)
    result = {
        "city": cli.city, "training_dates_exclusive_end": train_end,
        "aux_train_date_indices": [int(train_days[0]), int(train_days[-1])],
        "aux_holdout_date_indices": [int(holdout_days[0]), int(holdout_days[-1])],
        "aux_train_rows": row_summary(train_rows), "aux_holdout_rows": row_summary(holdout_rows),
        "macro_undefined_total": int((macro == -1).sum()),
        "station_undefined_total": int((station == -1).sum()),
        "all_daily_texts": len(template["daily_texts"]),
        "all_unique_station_texts": len(template["unique_point_texts"]),
        "template_sha256": template_digest(template),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("audit", "train", "cache"):
        one = sub.add_parser(name)
        one.add_argument("--project-root", type=Path, default=DEFAULT_ROOT)
        one.add_argument("--city", choices=("SH", "ZZ"), required=True)
        if name != "cache":
            one.add_argument("--holdout-fraction", type=float, default=0.1)
        if name != "audit":
            one.add_argument("--output", type=Path, required=True)
            one.add_argument("--device", default="cpu")
            one.add_argument("--batch-size", type=int, default=16)
        if name == "train":
            one.add_argument("--model-name", default=MODEL_NAME)
            one.add_argument("--allow-download", action="store_true")
            one.add_argument("--seed", type=int, default=0)
            one.add_argument("--max-epochs", type=int, default=5)
            one.add_argument("--patience", type=int, default=2)
            one.add_argument("--learning-rate", type=float, default=2e-5)
            one.add_argument("--weight-decay", type=float, default=0.01)
            one.add_argument("--macro-max-tokens", type=int, default=200)
            one.add_argument("--station-max-tokens", type=int, default=64)
    return p


if __name__ == "__main__":
    command = parser().parse_args()
    if command.command == "audit":
        audit_command(command)
    elif command.command == "train":
        train_command(command)
    else:
        cache_command(command)
