"""Trend-supervised structured-event control for the D2TST novelty study.

The news is encoded with the same trainable DeBERTa backbone used by the
textual trend experiment. Shopping-festival categories and station outbreak/
risk counts enter small structured branches instead of being verbalized.
Inputs never contain demand or supply: those values are used for labels only.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline import make_templates


def calculate_trend_labels(ds):
    """Paper's binary sign of R_t - R_(t-1), with undefined rows set to -1.

    Returns macro [D] (city demand and supply sums) and station [D,N].
    Advantage = 0 for a nonpositive change; Disadvantage = 1 otherwise.
    A ratio with demand=supply=0 is undefined, including as a previous day.
    """
    values = np.asarray(ds, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != 2:
        raise ValueError("ds must be [date,station,demand_or_supply]")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("demand and supply must be finite nonnegative counts")

    def labels(counts):
        demand, supply = counts[..., 0], counts[..., 1]
        norm = np.hypot(demand, supply)
        ratio = np.full(norm.shape, np.nan, dtype=np.float64)
        np.divide(np.abs(demand - supply), norm, out=ratio, where=norm > 0)
        result = np.full(norm.shape, -1, dtype=np.int8)
        valid = np.isfinite(ratio[1:]) & np.isfinite(ratio[:-1])
        result[1:][valid] = (ratio[1:][valid] - ratio[:-1][valid] > 0).astype(np.int8)
        return result

    return labels(values.sum(axis=1)), labels(values)


def chronological_aux_dates(macro_labels, station_labels, train_end, holdout_fraction=0.1):
    """Split calendar dates before filtering undefined labels, as text pilot."""
    macro = np.asarray(macro_labels)
    station = np.asarray(station_labels)
    if macro.ndim != 1 or station.ndim != 2 or station.shape[0] != len(macro):
        raise ValueError("macro [D] and station [D,N] labels must align")
    if not (3 < train_end <= len(macro)):
        raise ValueError("train_end must be within the available dates")
    if not (0 < holdout_fraction < 1):
        raise ValueError("holdout_fraction must lie between zero and one")
    eligible = np.arange(1, train_end, dtype=np.int64)
    holdout_size = max(1, math.ceil(len(eligible) * holdout_fraction))
    if holdout_size >= len(eligible):
        raise ValueError("Auxiliary training dates would be empty")
    return eligible[:-holdout_size], eligible[-holdout_size:]


def example_rows(dates, macro_labels, station_labels):
    """[date, node, label], where node=-1 denotes one macro example."""
    rows = []
    for date in dates:
        date = int(date)
        if macro_labels[date] >= 0:
            rows.append((date, -1, int(macro_labels[date])))
        for node in np.flatnonzero(station_labels[date] >= 0):
            rows.append((date, int(node), int(station_labels[date, node])))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3)


def structured_event_fields(data, train_dates):
    """Build festival ID and train-date-standardized counts with missing flags.

    The flags preserve the fact that a source event value was missing; a plain
    zero cannot represent the string ``nan`` visible to the text condition.
    Zero imputation and normalization are fitted only on auxiliary train dates.
    """
    festival = np.asarray(data["festival"])
    outbreak = np.asarray(data["outbreak"], dtype=np.float64)
    risk = np.asarray(data["risk"], dtype=np.float64)
    if outbreak.shape != risk.shape or festival.shape[0] != outbreak.shape[0]:
        raise ValueError("Event arrays do not share a date axis")
    if festival.shape[1] <= 6:
        raise ValueError("Festival field 6 is missing")
    category = (festival[:, 6] == 1).astype(np.int64)
    numerical = []
    statistics = {}
    for name, raw in (("outbreak", outbreak), ("risk", risk)):
        missing = ~np.isfinite(raw)
        imputed = np.where(missing, 0, raw)
        train_values = imputed[np.asarray(train_dates, dtype=np.int64)]
        mean = float(train_values.mean())
        std = float(train_values.std(ddof=1))
        if not np.isfinite(std) or std <= 0:
            std = 1.0
        normalized = (imputed - mean) / std
        numerical.append(normalized.astype(np.float32))
        numerical.append(missing.astype(np.float32))
        statistics[name] = {"mean": mean, "std": std,
                            "missing_training_values": int(missing[train_dates].sum())}
    fields = np.stack(numerical, axis=-1)
    if not np.isfinite(fields).all():
        raise ValueError("Nonfinite structured event feature")
    return category, fields, statistics


def make_structured_prompts(data, mask_token):
    """Same news titles as TEE, while structured events stay out of prompts."""
    source = make_templates(data, "news_only")
    if any(mask_token in value for value in source["daily_texts"]):
        raise ValueError("A news title already contains the tokenizer mask token")
    daily = [f"今日的{mask_token}信息：{text}" for text in source["daily_texts"]]
    station = f"该站点的{mask_token}信息："
    return daily, station


class StructuredTrendEncoder(nn.Module):
    """Shared DeBERTa, separate category and numeric paths, binary trend heads."""

    def __init__(self, backbone, hidden_size=768):
        super().__init__()
        self.backbone = backbone
        # Construct the shared head first so its seeded initialization aligns
        # with the text pilot before structured-branch parameters consume RNG.
        self.trend_head = nn.Linear(hidden_size, 2)
        self.festival_embedding = nn.Embedding(2, hidden_size)
        self.numeric_branch = nn.Sequential(
            nn.Linear(4, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size))
        self.macro_norm = nn.LayerNorm(hidden_size)
        self.station_norm = nn.LayerNorm(hidden_size)

    def masked_state(self, input_ids, attention_mask, mask_token_id):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Token IDs and attention masks must be matching matrices")
        mask = (input_ids == mask_token_id) & attention_mask.bool()
        if not torch.all(mask.sum(dim=1) == 1):
            raise ValueError("Every auxiliary prompt must contain exactly one [MASK]")
        state = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return state[torch.arange(len(input_ids), device=input_ids.device), mask.int().argmax(dim=1)]

    def macro_representation(self, state, festival):
        return self.macro_norm(state + self.festival_embedding(festival))

    def station_representation(self, state, numeric):
        return self.station_norm(state + self.numeric_branch(numeric))

    def forward(self, input_ids, attention_mask, mask_token_id, is_macro, festival, numeric):
        state = self.masked_state(input_ids, attention_mask, mask_token_id)
        rep = state.new_empty(state.shape)
        macro = is_macro.bool()
        if macro.any():
            rep[macro] = self.macro_representation(state[macro], festival[macro])
        if (~macro).any():
            rep[~macro] = self.station_representation(state[~macro], numeric[~macro])
        return self.trend_head(rep)


def encode_prompts(tokenizer, daily, station, max_daily_tokens=200, max_station_tokens=64):
    """Pre-tokenize in date order, without silently truncating the trend mask."""
    if tokenizer.mask_token_id is None or tokenizer.mask_token is None:
        raise ValueError("Tokenizer has no mask token")
    tokenized_daily = tokenizer(daily, truncation=True, padding="max_length",
                                max_length=max_daily_tokens, return_tensors="pt")
    tokenized_station = tokenizer([station], truncation=True, padding="max_length",
                                  max_length=max_station_tokens, return_tensors="pt")
    for payload in (tokenized_daily, tokenized_station):
        present = (payload["input_ids"] == tokenizer.mask_token_id) & payload["attention_mask"].bool()
        if not torch.all(present.sum(dim=1) == 1):
            raise ValueError("A trend mask was removed or duplicated during tokenization")
    return tokenized_daily, tokenized_station


def make_token_batch(rows, daily_tokens, station_tokens, category, numeric, device):
    """Construct one mixed macro/station batch from pre-tokenized prompts."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 3 or len(rows) == 0:
        raise ValueError("Rows must be nonempty [date,node,label]")
    day = rows[:, 0]
    node = rows[:, 1]
    macro = node == -1
    width = daily_tokens["input_ids"].shape[1] if macro.any() else station_tokens["input_ids"].shape[1]
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    attention = torch.zeros_like(ids)
    for selected, payload, source_rows in (
            (macro, daily_tokens, day[macro]),
            (~macro, station_tokens, np.zeros((~macro).sum(), dtype=np.int64))):
        if not selected.any():
            continue
        positions = np.flatnonzero(selected)
        source_rows = torch.as_tensor(source_rows, dtype=torch.long)
        length = payload["input_ids"].shape[1]
        ids[positions, :length] = payload["input_ids"][source_rows]
        attention[positions, :length] = payload["attention_mask"][source_rows]
    selected_numeric = np.zeros((len(rows), 4), dtype=np.float32)
    selected_numeric[~macro] = numeric[day[~macro], node[~macro]]
    return dict(input_ids=ids.to(device), attention_mask=attention.to(device),
                is_macro=torch.as_tensor(macro, dtype=torch.bool, device=device),
                festival=torch.as_tensor(category[day], dtype=torch.long, device=device),
                numeric=torch.as_tensor(selected_numeric, dtype=torch.float32, device=device),
                label=torch.as_tensor(rows[:, 2], dtype=torch.long, device=device))


@torch.no_grad()
def export_embeddings(model, daily_tokens, station_tokens, category, numeric,
                      mask_token_id, device, batch_size=16):
    """Export frozen features accepted by the unchanged CachedEFR predictor."""
    model.eval()
    daily = []
    for start in range(0, len(category), batch_size):
        end = min(start + batch_size, len(category))
        ids = daily_tokens["input_ids"][start:end].to(device)
        mask = daily_tokens["attention_mask"][start:end].to(device)
        state = model.masked_state(ids, mask, mask_token_id)
        daily.append(model.macro_representation(
            state, torch.as_tensor(category[start:end], dtype=torch.long, device=device)).cpu().numpy())
    unique, inverse = np.unique(numeric.reshape(-1, 4), axis=0, return_inverse=True)
    station_id = station_tokens["input_ids"].to(device)
    station_mask = station_tokens["attention_mask"].to(device)
    base = model.masked_state(station_id, station_mask, mask_token_id)
    points = []
    for start in range(0, len(unique), batch_size):
        values = torch.as_tensor(unique[start:start + batch_size], dtype=torch.float32, device=device)
        state = base.expand(len(values), -1)
        points.append(model.station_representation(state, values).cpu().numpy())
    features = {"daily": np.concatenate(daily).astype(np.float32),
                "point": np.concatenate(points).astype(np.float32),
                "point_indices": inverse.reshape(numeric.shape[:2]).astype(np.int64)}
    if features["daily"].shape[1] != 768 or features["point"].shape[1] != 768:
        raise ValueError("Forecast adapter requires 768-dimensional cached features")
    if not np.isfinite(features["daily"]).all() or not np.isfinite(features["point"]).all():
        raise ValueError("Nonfinite exported features")
    return features
