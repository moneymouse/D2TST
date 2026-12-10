"""Pure data logic for an isolated, chronological trend-word pilot.

No downstream target, validation-date demand, or test-date demand is needed to
construct these auxiliary labels.  A zero-demand/zero-supply pair has no
defined ratio and is never assigned a trend word.
"""

from __future__ import annotations

import math

import numpy as np


ADVANTAGE = 0
DISADVANTAGE = 1
UNDEFINED = -1


def balance_ratio(demand, supply):
    """Return |d-s| / hypot(d,s), with NaN at (0,0)."""
    demand = np.asarray(demand, dtype=np.float64)
    supply = np.asarray(supply, dtype=np.float64)
    if demand.shape != supply.shape:
        raise ValueError("Demand and supply must have identical shapes")
    if not np.isfinite(demand).all() or not np.isfinite(supply).all():
        raise ValueError("Demand and supply must be finite")
    if (demand < 0).any() or (supply < 0).any():
        raise ValueError("Demand and supply counts must be nonnegative")
    norm = np.hypot(demand, supply)
    result = np.full(norm.shape, np.nan, dtype=np.float64)
    np.divide(np.abs(demand - supply), norm, out=result, where=norm > 0)
    return result


def trend_labels(ds_train):
    """Compute macro [T] and station [T,N] labels from training dates only.

    A trend at t compares R_t with R_(t-1), both on historical training dates.
    The city-wide macro ratio is calculated *after* summing station counts.
    Labels are 0 for a non-increase (Advantage), 1 for an increase
    (Disadvantage), and -1 when either ratio is undefined or t=0.
    """
    ds_train = np.asarray(ds_train, dtype=np.float64)
    if ds_train.ndim != 3 or ds_train.shape[-1] != 2 or ds_train.shape[0] < 2:
        raise ValueError("Expected training counts [at least 2 days,N,2]")
    station_ratio = balance_ratio(ds_train[..., 0], ds_train[..., 1])
    city_counts = ds_train.sum(axis=1)
    macro_ratio = balance_ratio(city_counts[:, 0], city_counts[:, 1])

    def encode(ratio):
        labels = np.full(ratio.shape, UNDEFINED, dtype=np.int8)
        valid = np.isfinite(ratio[1:]) & np.isfinite(ratio[:-1])
        labels[1:][valid] = (ratio[1:][valid] > ratio[:-1][valid]).astype(np.int8)
        return labels

    return encode(macro_ratio), encode(station_ratio)


def auxiliary_date_split(train_end, holdout_fraction=0.1):
    """Split eligible dates 1..train_end-1 into earlier train/later holdout.

    This date-level holdout is wholly inside the forecasting training block.
    No auxiliary label ever uses a demand/supply date >= train_end.
    """
    train_end = int(train_end)
    if train_end < 4:
        raise ValueError("At least four chronological training dates are required")
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be strictly between 0 and 1")
    eligible = np.arange(1, train_end, dtype=np.int64)
    holdout_count = max(1, int(math.ceil(len(eligible) * holdout_fraction)))
    if holdout_count >= len(eligible):
        raise ValueError("No auxiliary training dates remain")
    return eligible[:-holdout_count], eligible[-holdout_count:]


def example_index(macro_labels, station_labels, days):
    """One macro row and one row per valid station on each selected date.

    Rows contain (modality, date index, station index, binary label). A station
    index of -1 denotes the macro text. Invalid (0,0) labels are omitted.
    """
    macro_labels = np.asarray(macro_labels)
    station_labels = np.asarray(station_labels)
    days = np.asarray(days, dtype=np.int64)
    if macro_labels.ndim != 1 or station_labels.ndim != 2:
        raise ValueError("Expected macro [T] and station [T,N] labels")
    if station_labels.shape[0] != len(macro_labels):
        raise ValueError("Macro and station date counts disagree")
    if days.ndim != 1 or (days < 1).any() or (days >= len(macro_labels)).any():
        raise ValueError("Selected dates must be within the training label span")
    if len(np.unique(days)) != len(days):
        raise ValueError("Selected dates must be unique")
    rows = []
    for day in days:
        day = int(day)
        label = int(macro_labels[day])
        if label != UNDEFINED:
            rows.append(("macro", day, -1, label))
        for station, value in enumerate(station_labels[day]):
            label = int(value)
            if label != UNDEFINED:
                rows.append(("station", day, station, label))
    return rows


def masked_texts(template_payload, mask_token):
    """Insert exactly one real tokenizer mask in each current-code text.

    The current TEE's event contents are kept verbatim. Only a masked trend
    preamble is added. A literal mask in a news title is rejected rather than
    silently producing ambiguous pooling locations.
    """
    if not mask_token or not isinstance(mask_token, str):
        raise ValueError("Tokenizer must provide a nonempty mask_token")
    daily_base = template_payload["daily_texts"]
    point_base = template_payload["unique_point_texts"]
    for value in [*daily_base, *point_base]:
        if mask_token in value:
            raise ValueError("An event text already contains the mask token")
    daily = [f"今日的{mask_token}信息：{value}" for value in daily_base]
    point = [f"该站点的{mask_token}信息：{value}" for value in point_base]
    point_indices = np.asarray(template_payload["point_text_indices"], dtype=np.int64)
    if point_indices.shape[0] != len(daily):
        raise ValueError("Daily and station text date counts disagree")
    if point_indices.size and (point_indices.min() < 0 or point_indices.max() >= len(point)):
        raise ValueError("Station text index is out of bounds")
    return daily, point, point_indices
