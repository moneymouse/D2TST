"""Focused synthetic checks for labels, chronology, structured branches and cache."""

from pathlib import Path
import sys
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from structured_control import (  # noqa: E402
    StructuredTrendEncoder, calculate_trend_labels, chronological_aux_dates,
    example_rows, export_embeddings, make_structured_prompts, make_token_batch,
    structured_event_fields,
)
from run_structured_aux import (  # noqa: E402
    labels_and_rows, load_events, load_training_counts, training_counts_hash,
)


class TinyBackbone(nn.Module):
    def __init__(self, width=768):
        super().__init__()
        self.embedding = nn.Embedding(128, width)

    def forward(self, input_ids, attention_mask):
        return type("Output", (), {"last_hidden_state": self.embedding(input_ids)})()


def test_label_formula_and_undefined_previous_day():
    ds = np.array([
        [[0, 0], [2, 2]],
        [[1, 1], [2, 2]],
        [[2, 1], [2, 2]],
        [[2, 2], [2, 2]],
    ], dtype=np.float32)
    macro, station = calculate_trend_labels(ds)
    assert macro.tolist() == [-1, 0, 1, 0]
    assert station[:, 0].tolist() == [-1, -1, 1, 0]
    assert station[:, 1].tolist() == [-1, 0, 0, 0]


def test_date_holdout_is_calendar_based_and_strictly_pre_cutoff():
    macro = np.full(22, -1, dtype=np.int8)
    station = np.full((22, 2), -1, dtype=np.int8)
    macro[1:18] = 0
    train, holdout = chronological_aux_dates(macro, station, train_end=21,
                                              holdout_fraction=0.1)
    assert train.tolist() == list(range(1, 19))
    assert holdout.tolist() == [19, 20]
    assert len(example_rows(holdout, macro, station)) == 0  # filter labels after date split
    assert train.max() < 21 and holdout.max() < 21


def test_label_and_date_protocol_matches_text_pilot():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "novelty_trend_mask"))
    from trend_core import auxiliary_date_split, trend_labels
    rng = np.random.default_rng(7)
    ds = rng.integers(0, 9, size=(40, 5, 2)).astype(np.float32)
    ds[5, 1] = 0
    ds[6, 1] = 0
    macro, station = calculate_trend_labels(ds)
    text_macro, text_station = trend_labels(ds)
    assert np.array_equal(macro, text_macro)
    assert np.array_equal(station, text_station)
    ours = chronological_aux_dates(macro, station, 30)
    theirs = auxiliary_date_split(30)
    assert all(np.array_equal(a, b) for a, b in zip(ours, theirs))


def test_prompts_keep_text_preambles_and_news_without_event_words():
    events = {"news": np.array([["News A"], ["News B"]]),
              "festival": np.array([[0, 0, 0, 0, 0, 0, 0],
                                    [0, 0, 0, 0, 0, 0, 1]]),
              "outbreak": np.array([[0.], [7.]]),
              "risk": np.array([[0.], [3.]])}
    daily, station = make_structured_prompts(events, "[MASK]")
    assert daily[0] == "今日的[MASK]信息：发生了如下新闻：News A"
    assert daily[1] == "今日的[MASK]信息：发生了如下新闻：News B"
    assert "购物节" not in daily[1]
    assert station == "该站点的[MASK]信息："


def test_demand_supply_is_materialized_only_before_cutoff(tmp_path):
    disk = np.ones((2, 2, 10), dtype=np.float32)
    disk[:, :, 7:] = np.nan
    path = tmp_path / "ds.npy"
    np.save(path, disk)
    args = SimpleNamespace(total_seq_len=10, num_nodes=2, train_ratio=0.7,
                           ds_path=str(path))
    counts, train_end = load_training_counts(args)
    assert train_end == 7 and counts.shape == (7, 2, 2)
    assert np.isfinite(counts).all()
    original_hash = training_counts_hash(args)
    assert original_hash["train_end_exclusive"] == 7
    disk[:, :, 8:] = 9999
    np.save(path, disk)
    assert training_counts_hash(args) == original_hash
    disk[:, :, 5] = 2
    np.save(path, disk)
    assert training_counts_hash(args)["sha256"] != original_hash["sha256"]


def test_source_config_audit_path_has_matching_date_and_station_axes(tmp_path):
    (tmp_path / "config").mkdir()
    np.save(tmp_path / "ds.npy", np.ones((2, 2, 10), dtype=np.float32))
    np.save(tmp_path / "outbreak.npy", np.zeros((2, 10), dtype=np.float32))
    np.save(tmp_path / "risk.npy", np.zeros((2, 10), dtype=np.float32))
    np.save(tmp_path / "festival.npy", np.zeros((10, 7), dtype=np.int64))
    np.save(tmp_path / "news.npy", np.full((10, 1, 1), "news", dtype=object))
    (tmp_path / "config" / "data.conf").write_text(
        "[data]\nnum_nodes=2\ntotal_seq_len=10\ntrain_ratio=0.7\n"
        "[file]\nds_path=ds.npy\noutbreak_path=outbreak.npy\n"
        "risk_path=risk.npy\nfestival_path=festival.npy\nnews_path=news.npy\n",
        encoding="utf-8")
    args, events = load_events(tmp_path, "SH")
    assert events["outbreak"].shape == (10, 2)
    assert events["news"].shape == (10, 1)
    train_end, train_days, holdout_days, train_rows, holdout_rows = labels_and_rows(args, 0.1)
    assert train_end == 7
    assert train_days.tolist() == [1, 2, 3, 4, 5]
    assert holdout_days.tolist() == [6]
    assert len(train_rows) == 15 and len(holdout_rows) == 3


def test_numeric_normalization_uses_training_dates_only_and_retains_missingness():
    data = {
        "festival": np.array([[0, 0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, 1],
                              [0, 0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, 0]]),
        "outbreak": np.array([[1., 2.], [2., 3.], [1000., 2000.], [3000., 4000.]]),
        "risk": np.array([[np.nan, 1.], [2., 3.], [1000., 2000.], [3000., 4000.]]),
    }
    category, numeric, stats = structured_event_fields(data, np.array([0, 1]))
    assert category.tolist() == [0, 1, 0, 0]
    assert numeric.shape == (4, 2, 4)
    assert numeric[0, 0, 3] == 1
    assert numeric[0, 1, 3] == 0
    assert stats["outbreak"]["mean"] == 2.0
    assert stats["risk"]["mean"] == 1.5
    assert np.isfinite(numeric).all()


def test_mixed_batch_backpropagates_to_news_category_and_numeric_branches():
    model = StructuredTrendEncoder(TinyBackbone(width=8), hidden_size=8)
    daily = {"input_ids": torch.tensor([[1, 99, 2, 0], [2, 99, 3, 0]]),
             "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]])}
    station = {"input_ids": torch.tensor([[4, 99, 5]]),
               "attention_mask": torch.tensor([[1, 1, 1]])}
    category = np.array([0, 1])
    numeric = np.ones((2, 2, 4), dtype=np.float32)
    rows = np.array([[0, -1, 0], [1, 0, 1], [1, -1, 1]])
    batch = make_token_batch(rows, daily, station, category, numeric, "cpu")
    logits = model(batch["input_ids"], batch["attention_mask"], 99,
                   batch["is_macro"], batch["festival"], batch["numeric"])
    assert logits.shape == (3, 2)
    F.cross_entropy(logits, batch["label"]).backward()
    assert model.backbone.embedding.weight.grad is not None
    assert model.festival_embedding.weight.grad is not None
    assert model.numeric_branch[0].weight.grad is not None


def test_cache_interface_and_station_deduplication():
    model = StructuredTrendEncoder(TinyBackbone(), hidden_size=768)
    daily = {"input_ids": torch.tensor([[1, 99, 2], [2, 99, 3]]),
             "attention_mask": torch.ones((2, 3), dtype=torch.long)}
    station = {"input_ids": torch.tensor([[4, 99, 5]]),
               "attention_mask": torch.ones((1, 3), dtype=torch.long)}
    numeric = np.zeros((2, 2, 4), dtype=np.float32)
    numeric[1, 0, 0] = 1
    feature = export_embeddings(model, daily, station, np.array([0, 1]),
                                numeric, 99, "cpu", batch_size=2)
    assert feature["daily"].shape == (2, 768)
    assert feature["point"].shape == (2, 768)
    assert feature["point_indices"].shape == (2, 2)
    assert feature["point_indices"][0, 0] == feature["point_indices"][0, 1]
    assert feature["point_indices"][1, 0] != feature["point_indices"][1, 1]
    assert np.isfinite(feature["point"]).all()


def test_feature_cache_is_accepted_by_shared_forecast_adapter(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "novelty_forecast_adapter"))
    from feature_cache import load_feature_cache
    npz_path = tmp_path / "features.npz"
    np.savez_compressed(npz_path, daily=np.zeros((4, 768), dtype=np.float32),
                        point=np.zeros((2, 768), dtype=np.float32),
                        point_indices=np.array([[0, 1], [0, 0], [1, 1], [1, 0]]))
    digest = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    (tmp_path / "cache_manifest.json").write_text(json.dumps({
        "city": "SH", "protocol": "chronological", "split_seed": 3,
        "num_days": 4, "num_nodes": 2, "train_target_end_exclusive": 2,
        "feature_sha256": digest,
        "no_forecast_validation_or_test_labels_used": True,
    }), encoding="utf-8")
    data = {"city": "SH", "protocol": "chronological", "split_seed": 3,
            "ds": np.zeros((4, 2, 2)),
            "split_metadata": {"train_target_end_exclusive": 2}}
    cache, audit = load_feature_cache(npz_path, data)
    assert cache["daily"].shape == (4, 768)
    assert cache["point_indices"].shape == (4, 2)
    assert audit["feature_cache_sha256"] == digest
