"""Lightweight input preparation for supplemental experiments.

No training script is imported, no original project file is changed, and no
tokenizer/model is loaded here. ``current`` reproduces each city's existing
window split and training-input normalization. SH and ZZ intentionally have
different current splits and current model families.
"""

from __future__ import annotations

import configparser
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def _typed_value(value):
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def read_config(project_root, city="SH"):
    """Return an argparse-compatible namespace, with absolute file paths."""
    root = Path(project_root).expanduser().resolve()
    city = city.upper()
    if city not in {"SH", "ZZ"}:
        raise ValueError("city must be SH or ZZ")
    path = root / "config" / ("data.conf" if city == "SH" else "data_zz.conf")
    parser = configparser.ConfigParser()
    # ConfigParser lowercases T by default, while the training code uses args.T.
    parser.optionxform = str
    if not parser.read(path, encoding="utf-8"):
        raise FileNotFoundError(path)
    values = {}
    for section in parser.sections():
        for key, value in parser[section].items():
            if section == "file":
                file_path = Path(value).expanduser()
                values[key] = str(file_path if file_path.is_absolute() else root / file_path)
            else:
                values[key] = _typed_value(value)
    values["config"] = str(path)
    return SimpleNamespace(**values)


def make_splits(num_days, args, city="SH", split_seed=3, protocol="current"):
    """Return window starts and split metadata, preserving random_split order.

    For ``chronological``, target dates belong entirely to one disjoint date
    block. Validation/test inputs may use history from the preceding block.
    Windows with a target crossing a block boundary are omitted.
    """
    city = city.upper()
    if city not in {"SH", "ZZ"}:
        raise ValueError("city must be SH or ZZ")
    T, horizon = int(args.T), int(args.l)
    n = int(num_days) - T - horizon + 1
    if T < 1 or horizon < 1 or n < 1:
        raise ValueError("Insufficient dates for the requested input/target lengths")
    starts = np.arange(n, dtype=np.int64)
    if protocol == "current":
        # Both current launchers enumerate total_seq_len - (T + T) + 1.
        # Their configured T == l, so do not silently generalize this protocol.
        if T != horizon:
            raise ValueError("Current source protocol requires T == l; use chronological otherwise")
        n_train = int(n * float(args.train_ratio))
        n_val = int(n * float(args.val_ratio))
        n_test = n - n_train - n_val
        generator = torch.Generator().manual_seed(int(split_seed))
        if city == "SH":
            order = torch.randperm(n_train + n_val, generator=generator).numpy()
            splits = {
                "train": starts[order[:n_train]],
                "val": starts[order[n_train:]],
                "test": starts[n_train + n_val :],
            }
            description = "SH: random train/validation within first 90% of windows; tail test"
        else:
            order = torch.randperm(n, generator=generator).numpy()
            splits = {
                "train": starts[order[:n_train]],
                "val": starts[order[n_train : n_train + n_val]],
                "test": starts[order[n_train + n_val :]],
            }
            description = "ZZ: random train/validation/test over all windows"
        metadata = {"description": description, "discarded_boundary_windows": 0}
    elif protocol == "chronological":
        train_end = int(num_days * float(args.train_ratio))
        val_end = int(num_days * (float(args.train_ratio) + float(args.val_ratio)))
        first_target = starts + T
        target_end = first_target + horizon
        splits = {
            "train": starts[target_end <= train_end],
            "val": starts[(first_target >= train_end) & (target_end <= val_end)],
            "test": starts[(first_target >= val_end) & (target_end <= num_days)],
        }
        metadata = {
            "description": "Chronological target blocks; prior historical inputs allowed",
            "train_target_end_exclusive": train_end,
            "val_target_end_exclusive": val_end,
            "test_target_end_exclusive": int(num_days),
            "discarded_boundary_windows": n - sum(map(len, splits.values())),
        }
    else:
        raise ValueError("protocol must be current or chronological")
    if any(len(indices) == 0 for indices in splits.values()):
        raise ValueError("Every split must have at least one complete input/target window")
    return splits, metadata


def _training_stats(values, input_days):
    # Match FloatTensor -> window indexing -> torch.mean/std in both launchers.
    # Repeated dates in overlapping training inputs deliberately retain weight.
    tensor = torch.as_tensor(np.asarray(values), dtype=torch.float32)
    selected = tensor[torch.as_tensor(input_days, dtype=torch.long)]
    return {"mean": float(selected.mean()), "std": float(selected.std(unbiased=True))}


def _news_metadata(path, num_days):
    """Read only the small daily count table; no token/window expansion."""
    path = Path(path)
    if not path.is_file():
        return None, None
    counts = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"date", "标题是否疫情相关"}.issubset(reader.fieldnames or []):
            return None, None
        for row in reader:
            date = row["date"]
            if not date:
                continue
            count = row["标题是否疫情相关"]
            number = float(count) if count.strip() else 0.0
            counts[date] = counts.get(date, 0.0) + (0.0 if np.isnan(number) else number)
    dates = sorted(counts)
    if len(dates) != num_days:
        raise ValueError(f"Daily news CSV has {len(dates)} dates; data have {num_days}")
    return np.asarray(dates), np.asarray([counts[date] for date in dates], dtype=np.float32)


def load_city(project_root, city="SH", split_seed=3, protocol="current"):
    """Load raw arrays and training-only statistics for a city.

    Main arrays: ds [D,N,2], outbreak/risk [D,N], festival [D,F], news
    [D,K]. ``risk`` preserves its original NaNs/dtype for exact source text;
    ``risk_numeric`` replaces only NaNs by zero as in the current numeric path.
    ``mean``/``std`` are length-2 float32 arrays in demand/supply order. Results
    are deliberately not written anywhere by this function.
    """
    city = city.upper()
    args = read_config(project_root, city)
    ds_disk = np.load(args.ds_path)
    if ds_disk.ndim != 3 or ds_disk.shape[0] != 2:
        raise ValueError(f"Expected ds on disk [2,N,D], got {ds_disk.shape}")
    ds = ds_disk.transpose(2, 1, 0).astype(np.float32)
    days, nodes, _ = ds.shape
    if days != args.total_seq_len or nodes != args.num_nodes:
        raise ValueError(f"Data shape {ds.shape} disagrees with configured dates/nodes")
    if not np.isfinite(ds).all():
        raise ValueError("Demand/supply data contain nonfinite values")

    outbreak_disk = np.load(args.outbreak_path)
    risk_disk = np.load(args.risk_path)
    if outbreak_disk.shape != (nodes, days) or risk_disk.shape != (nodes, days):
        raise ValueError("Expected outbreak and risk arrays on disk [N,D]")
    outbreak = outbreak_disk.T.copy()
    risk = risk_disk.T.copy()
    risk_numeric = np.where(np.isnan(risk), 0, risk).astype(np.float32)
    festival = np.load(args.festival_path)
    if festival.ndim != 2 or festival.shape[0] != days or festival.shape[1] < 7:
        raise ValueError("Expected festival array [D,F] with at least 7 fields")
    # Reproduce the existing categorical path including the final-column choice.
    categorical = np.insert(festival, obj=7, values=100, axis=1)
    for a, b, code in ((0, 0, 0), (1, 0, 1), (0, 1, 2), (1, 1, 3)):
        categorical[:, 7][(categorical[:, 4] == a) & (categorical[:, 6] == b)] = code
    categorical = categorical[:, [0, 1, 2, -1]].astype(np.float32)
    categorical = np.where(np.isnan(categorical), 0, categorical).astype(np.int64)

    news_disk = np.load(args.news_path, allow_pickle=True)
    if news_disk.ndim != 3 or news_disk.shape[0] != days or news_disk.shape[2] < 1:
        raise ValueError("Expected news matrix [D,K,fields]")
    news = news_disk[:, :, 0].copy()
    news[news == None] = ""  # noqa: E711 -- exact existing missing-title behavior
    if any(not isinstance(value, str) for value in news.flat):
        raise ValueError("News titles must be strings or None, matching the current loader")
    splits, split_metadata = make_splits(days, args, city, split_seed, protocol)
    input_days = splits["train"][:, None] + np.arange(args.T, dtype=np.int64)[None, :]
    stats = {
        "demand": _training_stats(ds[:, :, 0:1], input_days),
        "supply": _training_stats(ds[:, :, 1:2], input_days),
        "outbreak": _training_stats(outbreak[:, :, None], input_days),
        "risk": _training_stats(risk_numeric[:, :, None], input_days),
    }
    for name in ("demand", "supply"):
        if not np.isfinite(stats[name]["std"]) or stats[name]["std"] <= 0:
            raise ValueError(f"Training {name} standard deviation is not positive/finite")
    dates, abnormal_count = _news_metadata(args.daily_news_text_labeled_full_date_path, days)
    if abnormal_count is not None:
        # Original code repeats this scalar at each station before torch.std.
        repeated = np.broadcast_to(abnormal_count[:, None, None], (days, nodes, 1)).copy()
        stats["abnormal_news_count"] = _training_stats(repeated, input_days)
    result = {
        "args": args,
        "cfg": vars(args).copy(),
        "city": city,
        "protocol": protocol,
        "split_seed": int(split_seed),
        "current_model_family": "d2tst_tee" if city == "SH" else "mulste_news_bert",
        "ds": ds,
        "outbreak": outbreak,
        "risk": risk,
        "risk_numeric": risk_numeric,
        "festival": festival,
        "festival_features": categorical,
        "news": news,
        "news_count": np.count_nonzero(news != "", axis=1),
        "abnormal_news_count": abnormal_count,
        "dates": dates,
        "splits": splits,
        "split_metadata": split_metadata,
        "train_indices": splits["train"],
        "val_indices": splits["val"],
        "test_indices": splits["test"],
        "stats": stats,
        "mean": np.asarray([stats[name]["mean"] for name in ("demand", "supply")], dtype=np.float32),
        "std": np.asarray([stats[name]["std"] for name in ("demand", "supply")], dtype=np.float32),
    }
    for channel, name in (("d", "demand"), ("s", "supply"), ("outbreak", "outbreak"), ("risk", "risk")):
        result[f"mean_{channel}"] = stats[name]["mean"]
        result[f"std_{channel}"] = stats[name]["std"]
    return result


def make_templates(data, variant="current"):
    """Format the same available information and deduplicate station texts.

    SH ``current`` exactly matches utils_fix_normalization.py, including empty
    news slots, Chinese punctuation, NumPy one-element array formatting and
    NaN text. ``paraphrase``/``keyvalue`` change wording/structure only. Calling
    this for ZZ is an explicit TEE extension, not its original BERT pipeline.
    ``news_only`` intentionally excludes numerical/categorical event content,
    for a fusion baseline receiving those fields separately.
    """
    if variant == "original":
        variant = "current"
    if variant not in {"current", "paraphrase", "keyvalue", "news_only"}:
        raise ValueError("Unknown template variant")
    news = np.asarray(data["news"])
    festival = np.asarray(data["festival"])[:, 6]
    outbreak = np.asarray(data["outbreak"])
    risk = np.asarray(data["risk"])
    if outbreak.ndim != 2 or risk.shape != outbreak.shape or len(news) != len(outbreak):
        raise ValueError("Misaligned news/station event arrays")
    daily_texts = []
    for day, titles in enumerate(news):
        joined = "、".join(titles)
        shopping = festival[day] == 1
        if variant == "current":
            text = ("今天是购物节，" if shopping else "") + "发生了如下新闻：" + joined
        elif variant == "paraphrase":
            text = ("今天是购物节，" if shopping else "") + "新闻报道如下：" + joined
        elif variant == "keyvalue":
            text = ("购物节；" if shopping else "") + "新闻：" + joined
        else:
            text = "发生了如下新闻：" + joined
        daily_texts.append(text)

    # Do not convert counts to Python scalars: source formatting is '[2]',
    # '[2.]', or '[nan]' depending on the original ndarray dtype and value.
    flat_outbreak = outbreak.reshape(-1, 1)
    flat_risk = risk.reshape(-1, 1)
    unique_point_texts = []
    text_to_index = {}
    point_indices = np.empty(outbreak.size, dtype=np.int64)
    for index, (outbreak_value, risk_value) in enumerate(zip(flat_outbreak, flat_risk)):
        if variant == "news_only" or (outbreak_value[0] == 0 and risk_value[0] == 0):
            text = ""
        elif variant == "current":
            text = f"该站点发生了{outbreak_value}件突发事件以及{risk_value}件高风险事件。"
        elif variant == "paraphrase":
            text = f"该站点的突发事件为{outbreak_value}件，高风险事件为{risk_value}件。"
        else:
            text = f"站点突发事件：{outbreak_value}件；高风险事件：{risk_value}件。"
        if text not in text_to_index:
            text_to_index[text] = len(unique_point_texts)
            unique_point_texts.append(text)
        point_indices[index] = text_to_index[text]
    return {
        "variant": variant,
        "daily_texts": daily_texts,
        "unique_point_texts": unique_point_texts,
        "point_text_indices": point_indices.reshape(outbreak.shape),
    }
