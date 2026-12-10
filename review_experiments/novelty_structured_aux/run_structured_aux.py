"""Train/cache the trend-supervised structured control; never train on test labels.

Usage: python run_structured_aux.py audit|train|cache --city SH [options]
The output NPZ is consumed by review_experiments/forecast_adapter, without
changing the forecast graph, temporal model, loss or evaluation.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from data_pipeline import read_config
from structured_control import (
    StructuredTrendEncoder, calculate_trend_labels, chronological_aux_dates,
    encode_prompts, example_rows, export_embeddings, make_structured_prompts,
    make_token_batch, structured_event_fields,
)


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1]
MODEL_NAME = "microsoft/deberta-v3-small"


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_counts_hash(args):
    """Hash only demand/supply dates before the chronological train cutoff."""
    train_end = int(int(args.total_seq_len) * float(args.train_ratio))
    disk = np.load(args.ds_path, mmap_mode="r")
    if disk.shape != (2, int(args.num_nodes), int(args.total_seq_len)):
        raise ValueError("Demand/supply source shape changed")
    selected = np.ascontiguousarray(disk[:, :, :train_end])
    digest = hashlib.sha256()
    digest.update(str(selected.shape).encode("ascii"))
    digest.update(str(selected.dtype).encode("ascii"))
    digest.update(selected.tobytes(order="C"))
    return {"path": str(args.ds_path), "train_end_exclusive": train_end,
            "sha256": digest.hexdigest(),
            "hash_scope": "chronological_training_dates_only"}


def save_json(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def load_events(root, city):
    """Read only exogenous inputs, with source date/station order unchanged."""
    args = read_config(root, city)
    days, nodes = int(args.total_seq_len), int(args.num_nodes)
    outbreak = np.load(args.outbreak_path)
    risk = np.load(args.risk_path)
    if outbreak.shape != (nodes, days) or risk.shape != (nodes, days):
        raise ValueError("Outbreak/risk source arrays must be [station,date]")
    festival = np.load(args.festival_path)
    if festival.ndim != 2 or festival.shape[0] != days or festival.shape[1] < 7:
        raise ValueError("Festival source array must be [date,at least 7 fields]")
    news_source = np.load(args.news_path, allow_pickle=True)
    if news_source.ndim != 3 or news_source.shape[0] != days or news_source.shape[2] < 1:
        raise ValueError("News source array must be [date,slot,field]")
    news = news_source[:, :, 0].copy()
    news[news == None] = ""  # noqa: E711 -- preserve source None handling
    if any(not isinstance(title, str) for title in news.flat):
        raise ValueError("A news title is neither a string nor None")
    return args, dict(outbreak=outbreak.T.copy(), risk=risk.T.copy(),
                      festival=festival, news=news)


def load_training_counts(args):
    """Materialize demand/supply only for the chronological training block."""
    days, nodes = int(args.total_seq_len), int(args.num_nodes)
    train_end = int(days * float(args.train_ratio))
    if not (4 <= train_end < days):
        raise ValueError("Invalid chronological training cutoff")
    disk = np.load(args.ds_path, mmap_mode="r")
    if disk.shape != (2, nodes, days):
        raise ValueError("Demand/supply source array must be [channel,station,date]")
    counts = np.asarray(disk[:, :, :train_end], dtype=np.float64).transpose(2, 1, 0).copy()
    return counts, train_end


def labels_and_rows(args, holdout_fraction):
    counts, train_end = load_training_counts(args)
    macro, station = calculate_trend_labels(counts)
    train_days, holdout_days = chronological_aux_dates(
        macro, station, train_end, holdout_fraction)
    train_rows = example_rows(train_days, macro, station)
    holdout_rows = example_rows(holdout_days, macro, station)
    if not len(train_rows) or not len(holdout_rows):
        raise ValueError("Auxiliary train/holdout must each have valid labels")
    return train_end, train_days, holdout_days, train_rows, holdout_rows


def row_summary(rows):
    result = {}
    for name, mask in (("macro", rows[:, 1] == -1), ("station", rows[:, 1] >= 0)):
        selected = rows[mask]
        result[name] = {"total": len(selected),
                        "advantage": int((selected[:, 2] == 0).sum()),
                        "disadvantage": int((selected[:, 2] == 1).sum())}
    return result


def source_hashes(args):
    sources = {"config": args.config,
               "outbreak": args.outbreak_path, "risk": args.risk_path,
               "festival": args.festival_path, "news": args.news_path,
               "data_pipeline": HERE / "data_pipeline.py",
               "runner": HERE / "run_structured_aux.py",
               "structured_control": HERE / "structured_control.py"}
    hashes = {name: {"path": str(path), "sha256": file_hash(path)}
              for name, path in sources.items()}
    hashes["demand_supply_training_slice"] = training_counts_hash(args)
    return hashes


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class RowDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def row_loader(rows, daily_tokens, station_tokens, category, numerical, device,
               batch_size, shuffle=False, generator=None):
    def collate(batch):
        return make_token_batch(np.stack(batch), daily_tokens, station_tokens,
                                category, numerical, device)
    return DataLoader(RowDataset(rows), batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=0, collate_fn=collate)


def evaluate(model, loader, mask_token_id):
    model.eval()
    totals = {name: {"loss": 0.0, "correct": 0, "n": 0}
              for name in ("all", "macro", "station")}
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["input_ids"], batch["attention_mask"], mask_token_id,
                           batch["is_macro"], batch["festival"], batch["numeric"])
            loss = F.cross_entropy(logits, batch["label"], reduction="none")
            correct = logits.argmax(dim=1) == batch["label"]
            for name, selection in (("all", torch.ones_like(batch["is_macro"])),
                                    ("macro", batch["is_macro"]),
                                    ("station", ~batch["is_macro"])):
                totals[name]["loss"] += float(loss[selection].sum())
                totals[name]["correct"] += int(correct[selection].sum())
                totals[name]["n"] += int(selection.sum())
    return {name: {"ce": item["loss"] / item["n"] if item["n"] else None,
                   "accuracy": item["correct"] / item["n"] if item["n"] else None,
                   "n": item["n"]}
            for name, item in totals.items()}


def save_best(model, tokenizer, checkpoint):
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(checkpoint, safe_serialization=False)
    tokenizer.save_pretrained(checkpoint)
    branch_state = {key: value.detach().cpu() for key, value in model.state_dict().items()
                    if not key.startswith("backbone.")}
    tmp = checkpoint / "structured_branch.pt.tmp"
    torch.save(branch_state, tmp)
    tmp.replace(checkpoint / "structured_branch.pt")


def audit_command(cli):
    args, events = load_events(cli.project_root, cli.city)
    train_end, train_days, holdout_days, train_rows, holdout_rows = labels_and_rows(
        args, cli.holdout_fraction)
    result = {"city": cli.city, "num_days": int(args.total_seq_len),
              "num_nodes": int(args.num_nodes), "train_target_end_exclusive": train_end,
              "aux_train_date_indices": [int(train_days[0]), int(train_days[-1])],
              "aux_holdout_date_indices": [int(holdout_days[0]), int(holdout_days[-1])],
              "train_rows": row_summary(train_rows), "holdout_rows": row_summary(holdout_rows),
              "event_fields": ["news", "shopping_festival_flag", "outbreak", "risk"]}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def train_command(cli):
    if cli.batch_size < 1 or cli.max_epochs < 1 or cli.patience < 1:
        raise ValueError("Epochs, patience and batch size must be positive")
    if cli.learning_rate <= 0 or cli.macro_max_tokens < 8 or cli.station_max_tokens < 8:
        raise ValueError("Invalid learning rate or token limit")
    output = Path(cli.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed_all(cli.seed)
    args, events = load_events(cli.project_root, cli.city)
    train_end, train_days, holdout_days, train_rows, holdout_rows = labels_and_rows(
        args, cli.holdout_fraction)
    category, numerical, statistics = structured_event_fields(events, train_days)
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cli.model_name, local_files_only=not cli.allow_download)
    daily, station = make_structured_prompts(events, tokenizer.mask_token)
    macro_lengths = tokenizer(daily, truncation=False, padding=False, return_length=True)["length"]
    station_lengths = tokenizer([station], truncation=False, padding=False, return_length=True)["length"]
    daily_tokens, station_tokens = encode_prompts(tokenizer, daily, station,
                                                   cli.macro_max_tokens, cli.station_max_tokens)
    generator = torch.Generator().manual_seed(cli.seed)
    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    train_loader = row_loader(train_rows, daily_tokens, station_tokens,
                              category, numerical, device, cli.batch_size,
                              shuffle=True, generator=generator)
    holdout_loader = row_loader(holdout_rows, daily_tokens, station_tokens,
                                category, numerical, device, cli.batch_size)
    backbone = AutoModel.from_pretrained(cli.model_name, local_files_only=not cli.allow_download)
    if int(backbone.config.hidden_size) != 768:
        raise ValueError("CachedEFR forecast adapter requires a 768-dimensional DeBERTa backbone")
    model = StructuredTrendEncoder(backbone, int(backbone.config.hidden_size)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cli.learning_rate,
                                  weight_decay=cli.weight_decay)
    manifest = {
        "status": "training", "created_utc": now_utc(), "pilot_kind": "chronological_structured_aux_control",
        "not_paper_2020_finetuning": True,
        "city": cli.city, "protocol": "chronological", "split_seed": cli.split_seed,
        "num_days": int(args.total_seq_len), "num_nodes": int(args.num_nodes),
        "train_target_end_exclusive": train_end, "train_end_exclusive": train_end,
        "aux_train_date_indices": [int(train_days[0]), int(train_days[-1])],
        "aux_holdout_date_indices": [int(holdout_days[0]), int(holdout_days[-1])],
        "aux_holdout_fraction": cli.holdout_fraction,
        "train_rows": row_summary(train_rows), "holdout_rows": row_summary(holdout_rows),
        "label_definition": "R=abs(d-s)/hypot(d,s); (0,0) undefined; 0 Advantage for delta<=0; 1 Disadvantage for delta>0",
        "macro_label": "city totals across stations before ratio", "station_label": "station daily counts",
        "feature_fields": {"macro": ["news_titles", "shopping_festival_flag"],
                           "station": ["outbreak_count", "risk_count", "missingness_flags"]},
        "numeric_train_date_statistics": statistics,
        "numeric_normalization": "zero-impute missing values; train-date mean and sample std; preserve missingness flags",
        "model_name": cli.model_name, "shared_encoder": True,
        "head": "shared two-class linear head on structured branch plus [MASK] state",
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                     if parameter.requires_grad),
        "structured_branch_parameters": sum(parameter.numel() for name, parameter in model.named_parameters()
                                             if not name.startswith("backbone.") and parameter.requires_grad),
        "mask_preambles": {"macro": "今日的[MASK]信息：", "station": "该站点的[MASK]信息："},
        "seed": cli.seed, "max_epochs": cli.max_epochs, "patience": cli.patience,
        "learning_rate": cli.learning_rate, "weight_decay": cli.weight_decay,
        "batch_size": cli.batch_size, "macro_max_tokens": cli.macro_max_tokens,
        "station_max_tokens": cli.station_max_tokens,
        "tokenization": {
            "macro": {"texts": len(daily), "truncated_texts": sum(length > cli.macro_max_tokens for length in macro_lengths),
                      "max_untruncated_tokens": max(macro_lengths)},
            "station": {"texts": 1, "truncated_texts": sum(length > cli.station_max_tokens for length in station_lengths),
                        "max_untruncated_tokens": max(station_lengths)},
        },
        "checkpoint_metric": "overall auxiliary holdout cross entropy",
        "source_hashes": source_hashes(args), "device": str(device),
        "limitations": ["Available event files omit the paper's weather fields.",
                        "This pilot uses the chronological training block, not the paper's separate 2020 corpus.",
                        "The binary head is MLM-like, not a full-vocabulary MLM head.",
                        "Structured branches add parameters beyond the shared text backbone."],
    }
    save_json(output / "manifest.json", manifest)
    best_ce, best_epoch, stale, optimizer_steps = float("inf"), None, 0, 0
    with (output / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_ce", "holdout_ce",
                                                        "holdout_accuracy", "holdout_macro_ce",
                                                        "holdout_macro_accuracy", "holdout_station_ce",
                                                        "holdout_station_accuracy", "is_best"])
        writer.writeheader()
        for epoch in range(1, cli.max_epochs + 1):
            model.train()
            sum_loss, count = 0.0, 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch["input_ids"], batch["attention_mask"], tokenizer.mask_token_id,
                               batch["is_macro"], batch["festival"], batch["numeric"])
                loss = F.cross_entropy(logits, batch["label"])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite auxiliary training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer_steps += 1
                sum_loss += float(loss.detach()) * len(batch["label"])
                count += len(batch["label"])
            scores = evaluate(model, holdout_loader, tokenizer.mask_token_id)
            holdout_ce = scores["all"]["ce"]
            if holdout_ce is None or not np.isfinite(holdout_ce):
                raise RuntimeError("Nonfinite auxiliary holdout loss")
            improved = holdout_ce < best_ce
            if improved:
                best_ce, best_epoch, stale = holdout_ce, epoch, 0
                save_best(model, tokenizer, output / "checkpoint")
            else:
                stale += 1
            writer.writerow({"epoch": epoch, "train_ce": sum_loss / count,
                             "holdout_ce": holdout_ce,
                             "holdout_accuracy": scores["all"]["accuracy"],
                             "holdout_macro_ce": scores["macro"]["ce"],
                             "holdout_macro_accuracy": scores["macro"]["accuracy"],
                             "holdout_station_ce": scores["station"]["ce"],
                             "holdout_station_accuracy": scores["station"]["accuracy"],
                             "is_best": int(improved)})
            stream.flush()
            print(f"epoch {epoch}: train CE={sum_loss/count:.5f}, holdout CE={holdout_ce:.5f}, best={best_epoch}", flush=True)
            if stale >= cli.patience:
                break
    manifest.update(status="trained", finished_utc=now_utc(), best_epoch=best_epoch,
                    best_holdout_ce=best_ce, optimizer_steps=optimizer_steps,
                    completed_epochs=epoch,
                    checkpoint_sha256={name: file_hash(output / "checkpoint" / name)
                                       for name in ("pytorch_model.bin", "structured_branch.pt")})
    save_json(output / "manifest.json", manifest)
    print(f"Trained checkpoint: {output / 'checkpoint'}")


def cache_command(cli):
    output = Path(cli.output).expanduser().resolve()
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "trained":
        raise ValueError("Completed auxiliary checkpoint required before caching")
    if manifest["city"] != cli.city:
        raise ValueError("Requested city differs from trained checkpoint")
    cache_path = output / "features.npz"
    if cache_path.exists():
        raise FileExistsError(cache_path)
    args, events = load_events(cli.project_root, cli.city)
    if source_hashes(args) != manifest["source_hashes"]:
        raise ValueError("Source event files or auxiliary code changed since training")
    for name, expected in manifest["checkpoint_sha256"].items():
        if file_hash(output / "checkpoint" / name) != expected:
            raise ValueError(f"Checkpoint file changed: {name}")
    train_start, train_last = manifest["aux_train_date_indices"]
    train_days = np.arange(train_start, train_last + 1, dtype=np.int64)
    category, numerical, statistics = structured_event_fields(events, train_days)
    if statistics != manifest["numeric_train_date_statistics"]:
        raise ValueError("Structured numeric normalization changed")
    from transformers import AutoModel, AutoTokenizer
    checkpoint = output / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    backbone = AutoModel.from_pretrained(checkpoint, local_files_only=True)
    model = StructuredTrendEncoder(backbone, int(backbone.config.hidden_size))
    branch = torch.load(checkpoint / "structured_branch.pt", map_location="cpu",
                        weights_only=True)
    missing, unexpected = model.load_state_dict(branch, strict=False)
    if unexpected or any(not key.startswith("backbone.") for key in missing):
        raise ValueError("Structured branch checkpoint is incomplete or incompatible")
    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    model.to(device).eval()
    daily, station = make_structured_prompts(events, tokenizer.mask_token)
    daily_tokens, station_tokens = encode_prompts(tokenizer, daily, station,
                                                   manifest["macro_max_tokens"],
                                                   manifest["station_max_tokens"])
    features = export_embeddings(model, daily_tokens, station_tokens, category,
                                 numerical, tokenizer.mask_token_id, device, cli.batch_size)
    temp = output / "features.npz.tmp"
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **features)
    temp.replace(cache_path)
    cache_manifest = {
        "status": "complete", "created_utc": now_utc(), "city": cli.city,
        "protocol": "chronological", "split_seed": manifest["split_seed"],
        "num_days": manifest["num_days"], "num_nodes": manifest["num_nodes"],
        "train_target_end_exclusive": manifest["train_target_end_exclusive"],
        "aux_train_date_indices": manifest["aux_train_date_indices"],
        "aux_holdout_date_indices": manifest["aux_holdout_date_indices"],
        "train_rows": manifest["train_rows"], "holdout_rows": manifest["holdout_rows"],
        "model_name": manifest["model_name"], "seed": manifest["seed"],
        "best_epoch": manifest["best_epoch"], "best_holdout_ce": manifest["best_holdout_ce"],
        "feature_file": str(cache_path), "feature_sha256": file_hash(cache_path),
        "daily_shape": list(features["daily"].shape),
        "point_shape": list(features["point"].shape),
        "point_indices_shape": list(features["point_indices"].shape),
        "feature_semantics": "news [MASK] state + separate categorical/numeric branches, frozen best auxiliary checkpoint",
        "downstream_interface": ["daily", "point", "point_indices"],
        "no_forecast_validation_or_test_labels_used": True,
    }
    save_json(output / "cache_manifest.json", cache_manifest)
    print(f"Saved structured feature cache: {cache_path}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("audit", "train", "cache"):
        one = sub.add_parser(name)
        one.add_argument("--project-root", type=Path, default=DEFAULT_ROOT)
        one.add_argument("--city", choices=("SH", "ZZ"), required=True)
        if name == "train":
            one.add_argument("--split-seed", type=int, default=3)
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
    cli = parser().parse_args()
    if cli.command == "audit":
        audit_command(cli)
    elif cli.command == "train":
        train_command(cli)
    else:
        cache_command(cli)
