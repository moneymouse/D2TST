"""Describe real input balances and fixed label rules; no model is trained.

All observations are CSV. Each split contributes unique historical input
dates, and date overlap between splits is explicitly recorded. Counterfactual
count changes perturb only the current day's one channel while keeping the
previous day's observed balance fixed; they are not new observed data.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import traceback

import numpy as np

from csv_io import write_csv


BINARY_THRESHOLDS = (-0.02, -0.01, 0.0, 0.01, 0.02)
STABLE_BANDS = (0.0, 0.005, 0.01, 0.02)
LOW_QUANTILE = 0.1
PERTURBATION_THRESHOLD = 0.0
OBSERVED_KIND = "real_data_input_diagnostic_no_auxiliary_or_prediction_training"
COUNTERFACTUAL_KIND = "real_data_counterfactual_count_perturbation"
SCOPE = "unique_historical_input_dates_per_split;dates_can_repeat_across_splits"


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else ""


def balance_ratio(demand, supply):
    demand = np.asarray(demand, dtype=np.float64)
    supply = np.asarray(supply, dtype=np.float64)
    norm = np.hypot(demand, supply)
    result = np.full(norm.shape, np.nan, dtype=np.float64)
    np.divide(np.abs(demand - supply), norm, out=result, where=norm != 0)
    return result


def unique_input_days(starts, length):
    starts = np.asarray(starts, dtype=np.int64)
    return np.unique((starts[:, None] + np.arange(length, dtype=np.int64)[None, :]).reshape(-1))


def finite_statistics(values, prefix):
    values = np.asarray(values)
    selected = values[np.isfinite(values)]
    return {
        prefix + "_finite": int(len(selected)),
        prefix + "_undefined": int(values.size - len(selected)),
        prefix + "_min": float(selected.min()) if len(selected) else "",
        prefix + "_max": float(selected.max()) if len(selected) else "",
        prefix + "_mean": float(selected.mean()) if len(selected) else "",
    }


def label_counts(values, kind, cutoff):
    """Return label counts over finite values and explicit undefined counts."""
    values = np.asarray(values).reshape(-1)
    finite = values[np.isfinite(values)]
    if kind == "binary":
        advantage = int(np.count_nonzero(finite <= cutoff))
        stable = 0
        disadvantage = int(np.count_nonzero(finite > cutoff))
        rule = "advantage:delta<=threshold;disadvantage:delta>threshold"
    elif kind == "three_class":
        advantage = int(np.count_nonzero(finite < -cutoff))
        stable = int(np.count_nonzero(np.abs(finite) <= cutoff))
        disadvantage = int(np.count_nonzero(finite > cutoff))
        rule = "advantage:delta<-band;stable:-band<=delta<=band;disadvantage:delta>band"
    else:
        raise ValueError("Unsupported label rule")
    count = len(finite)
    return {
        "label_kind": kind, "cutoff": float(cutoff), "rule": rule,
        "station_days": int(len(values)), "finite_denominator": int(count),
        "undefined": int(len(values) - count),
        "advantage": advantage, "stable": stable, "disadvantage": disadvantage,
        "advantage_fraction_of_finite": fraction(advantage, count),
        "stable_fraction_of_finite": fraction(stable, count),
        "disadvantage_fraction_of_finite": fraction(disadvantage, count),
    }


def diagnose_data(data):
    """Return CSV row lists for one city/protocol without writing anything."""
    ds = np.asarray(data["ds"], dtype=np.float64)
    if ds.ndim != 3 or ds.shape[-1] != 2 or not np.isfinite(ds).all():
        raise ValueError("Expected finite observed demand/supply [D,N,2]")
    if np.any(ds < 0):
        raise ValueError("Count diagnostics require nonnegative observed demand and supply")
    demand, supply = ds[..., 0], ds[..., 1]
    days_count, nodes_count = demand.shape
    total = demand + supply
    ratio = balance_ratio(demand, supply)
    previous_ratio = np.full_like(ratio, np.nan)
    previous_ratio[1:] = ratio[:-1]
    delta = ratio - previous_ratio
    zero_zero = (demand == 0) & (supply == 0)
    previous_zero_zero = np.zeros_like(zero_zero)
    previous_zero_zero[1:] = zero_zero[:-1]
    missing_previous = np.zeros_like(zero_zero)
    missing_previous[0] = True
    input_days = {split: unique_input_days(starts, data["args"].T)
                  for split, starts in data["splits"].items()}
    if "train" not in input_days:
        raise ValueError("A train split is required to set the low-activity threshold")
    if any(not len(days) or days.min() < 0 or days.max() >= days_count for days in input_days.values()):
        raise ValueError("Input-day indices are empty or outside observed data")
    train_totals = total[input_days["train"]]
    train_positive = train_totals[train_totals > 0]
    low_limit = float(np.quantile(train_positive, LOW_QUANTILE)) if len(train_positive) else 0.0
    base = {
        "city": data["city"], "protocol": data["protocol"], "split_seed": data["split_seed"],
        "scope": SCOPE, "low_activity_threshold": low_limit,
        "low_threshold_source": "train_unique_input_station_days_positive_demand_plus_supply",
        "low_quantile": LOW_QUANTILE, "low_quantile_method": "numpy_quantile_linear",
        "low_threshold_fit_positive_station_days": int(len(train_positive)),
    }
    rows = {name: [] for name in (
        "scope_summary", "scope_days", "balance_summary", "label_distribution", "count_perturbations"
    )}
    dates = data.get("dates")

    for split, days in input_days.items():
        identity = dict(base, split=split)
        overlap = {"overlap_unique_input_dates_" + other: int(np.intersect1d(days, other_days).size)
                   for other, other_days in input_days.items()}
        date_strings = dates[days] if dates is not None else None
        scope_row = dict(identity, analysis_type=OBSERVED_KIND,
                         windows=int(len(data["splits"][split])), unique_input_dates=int(len(days)),
                         input_day_index_min=int(days.min()), input_day_index_max=int(days.max()),
                         input_calendar_date_min=str(min(date_strings)) if date_strings is not None else "",
                         input_calendar_date_max=str(max(date_strings)) if date_strings is not None else "",
                         station_days=int(len(days) * nodes_count), **overlap)
        scope_row["input_dates_used_by_other_splits"] = int(sum(
            any(day in other_days for other, other_days in input_days.items() if other != split)
            for day in days
        ))
        scope_row["split_input_sets_are_disjoint"] = scope_row["input_dates_used_by_other_splits"] == 0
        scope_row["delta_previous_date_scope"] = "preceding_observed_calendar_index_even_if_outside_this_split_input_set"
        rows["scope_summary"].append(scope_row)
        for day in days:
            rows["scope_days"].append(dict(identity, day_index=int(day),
                calendar_date=str(dates[day]) if dates is not None else "",
                has_previous_observed_day=bool(day > 0),
                input_split_memberships=";".join(other for other, other_days in input_days.items() if day in other_days)))

        amounts = total[days]
        selected_ratio, selected_delta = ratio[days], delta[days]
        groups = {
            "all": np.ones(amounts.shape, dtype=bool),
            "zero_demand_and_supply": amounts == 0,
            "low_positive_activity": (amounts > 0) & (amounts <= low_limit),
            "above_low_activity_threshold": amounts > low_limit,
        }
        population = int(amounts.size)
        for group, mask in groups.items():
            group_id = dict(identity, group=group)
            n = int(mask.sum())
            summary = dict(group_id, analysis_type=OBSERVED_KIND, station_days=n,
                           split_station_day_denominator=population,
                           group_fraction_of_split_station_days=fraction(n, population),
                           zero_zero_count=int(np.count_nonzero(zero_zero[days] & mask)),
                           delta_current_zero_zero_count=int(np.count_nonzero(zero_zero[days] & mask)),
                           delta_previous_zero_zero_count=int(np.count_nonzero(previous_zero_zero[days] & mask)),
                           delta_current_or_previous_zero_zero_count=int(np.count_nonzero(
                               (zero_zero[days] | previous_zero_zero[days]) & mask)),
                           delta_missing_previous_observed_day_count=int(np.count_nonzero(missing_previous[days] & mask)),
                           **finite_statistics(selected_ratio[mask], "r"),
                           **finite_statistics(selected_delta[mask], "delta_r"))
            rows["balance_summary"].append(summary)
            for threshold in BINARY_THRESHOLDS:
                rows["label_distribution"].append(dict(group_id, analysis_type=OBSERVED_KIND,
                    **label_counts(selected_delta[mask], "binary", threshold)))
            for band in STABLE_BANDS:
                rows["label_distribution"].append(dict(group_id, analysis_type=OBSERVED_KIND,
                    **label_counts(selected_delta[mask], "three_class", band)))

        # Four separate perturbations, each applied to the current station-day
        # only. We do not perturb the entire sequence simultaneously and do not
        # fit/select a threshold using resulting label stability.
        for channel, observed in (("demand", demand[days]), ("supply", supply[days])):
            for direction in (-1, 1):
                proposed = observed + direction
                clipped = proposed < 0
                changed = np.maximum(proposed, 0)
                effective_change = changed - observed
                perturbed_demand = changed if channel == "demand" else demand[days]
                perturbed_supply = changed if channel == "supply" else supply[days]
                perturbed_ratio = balance_ratio(perturbed_demand, perturbed_supply)
                perturbed_delta = perturbed_ratio - previous_ratio[days]
                before_defined = np.isfinite(selected_delta)
                after_defined = np.isfinite(perturbed_delta)
                both_defined = before_defined & after_defined
                changed_label = ((selected_delta <= PERTURBATION_THRESHOLD)
                                 != (perturbed_delta <= PERTURBATION_THRESHOLD)) & both_defined
                after_zero_zero = (perturbed_demand == 0) & (perturbed_supply == 0)
                for group, mask in groups.items():
                    n = int(mask.sum())
                    denominator = int(np.count_nonzero(both_defined & mask))
                    flips = int(np.count_nonzero(changed_label & mask))
                    rows["count_perturbations"].append(dict(
                        identity, group=group, analysis_type=COUNTERFACTUAL_KIND,
                        perturbed_channel=channel, requested_count_change=direction,
                        perturbation_scope="one_current_station_day_channel_only;previous_observed_R_held_fixed",
                        group_assignment="unperturbed_current_demand_plus_supply",
                        lower_boundary_rule="clip_perturbed_count_to_zero",
                        label_kind="binary", threshold=PERTURBATION_THRESHOLD,
                        rule="advantage:delta<=threshold;disadvantage:delta>threshold",
                        station_days=n,
                        clipped_at_zero=int(np.count_nonzero(clipped & mask)),
                        effective_count_change_zero=int(np.count_nonzero((effective_change == 0) & mask)),
                        effective_count_change_mean=float(effective_change[mask].mean()) if n else "",
                        before_current_zero_zero=int(np.count_nonzero(zero_zero[days] & mask)),
                        after_current_zero_zero=int(np.count_nonzero(after_zero_zero & mask)),
                        previous_zero_zero_unchanged=int(np.count_nonzero(previous_zero_zero[days] & mask)),
                        missing_previous_observed_day=int(np.count_nonzero(missing_previous[days] & mask)),
                        before_defined=int(np.count_nonzero(before_defined & mask)),
                        before_undefined=int(np.count_nonzero(~before_defined & mask)),
                        after_defined=int(np.count_nonzero(after_defined & mask)),
                        after_undefined=int(np.count_nonzero(~after_defined & mask)),
                        undefined_both=int(np.count_nonzero(~before_defined & ~after_defined & mask)),
                        undefined_to_defined=int(np.count_nonzero(~before_defined & after_defined & mask)),
                        defined_to_undefined=int(np.count_nonzero(before_defined & ~after_defined & mask)),
                        both_defined_denominator=denominator, label_flips=flips,
                        label_flip_fraction_of_both_defined=fraction(flips, denominator),
                    ))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "results" / "real_data_diagnostics"))
    parser.add_argument("--cities", nargs="+", choices=("SH", "ZZ"), default=("SH", "ZZ"))
    parser.add_argument("--protocols", nargs="+", choices=("current", "chronological"), default=("current", "chronological"))
    parser.add_argument("--split-seed", type=int, default=3)
    args = parser.parse_args(argv)
    # Import lazily: numerical helper checks can run without loading Torch.
    from data_pipeline import load_city

    destination = Path(args.output).expanduser().resolve()
    combined = {name: [] for name in (
        "scope_summary", "scope_days", "balance_summary", "label_distribution", "count_perturbations"
    )}
    statuses = []
    for city in dict.fromkeys(args.cities):
        for protocol in dict.fromkeys(args.protocols):
            try:
                data = load_city(args.project_root, city, args.split_seed, protocol)
                findings = diagnose_data(data)
                for name, rows in findings.items():
                    combined[name].extend(rows)
                statuses.append(dict(city=city, protocol=protocol, split_seed=args.split_seed,
                    status="completed", time_utc=datetime.now(timezone.utc).isoformat(), error="",
                    label_distribution_rows=len(findings["label_distribution"]),
                    counterfactual_rows=len(findings["count_perturbations"])))
                print("{} {}: real-data diagnostics complete".format(city, protocol), flush=True)
            except Exception:
                error = traceback.format_exc()
                statuses.append(dict(city=city, protocol=protocol, split_seed=args.split_seed,
                    status="failed", time_utc=datetime.now(timezone.utc).isoformat(), error=error))
                print(error, flush=True)
    for name, rows in combined.items():
        if rows:
            write_csv(destination / (name + ".csv"), rows)
    write_csv(destination / "diagnostic_status.csv", statuses)
    parameters = {
        "analysis_type": OBSERVED_KIND,
        "ratio": "R_t=abs(demand_t-supply_t)/hypot(demand_t,supply_t);R=undefined for (0,0)",
        "delta": "DeltaR_t=R_t-R_(t-1);first_observed_day=undefined;previous_day_may_be_outside_split_input_set",
        "binary_thresholds_fixed_before_analysis": ";".join(map(str, BINARY_THRESHOLDS)),
        "three_class_stable_bands_fixed_before_analysis": ";".join(map(str, STABLE_BANDS)),
        "binary_rule": "advantage:delta<=threshold;disadvantage:delta>threshold",
        "three_class_rule": "advantage:delta<-band;stable:-band<=delta<=band;disadvantage:delta>band",
        "scope": SCOPE,
        "low_activity": "positive_demand_plus_supply<=10th_percentile_of_train_unique_input_station_days;linear_quantile",
        "zero_activity": "demand=0 and supply=0;excluded_from_low_positive_activity",
        "perturbation": "Four independent current-day changes: demand -1/+1; supply -1/+1; lower clip=0; previous_R fixed",
        "perturbation_type": COUNTERFACTUAL_KIND,
        "perturbation_label_threshold_fixed_before_analysis": PERTURBATION_THRESHOLD,
        "perturbation_flip_denominator": "Only station-days with both original and perturbed DeltaR finite; undefined transitions counted separately",
        "training": "None: no threshold-based auxiliary model or downstream prediction model is trained",
        "data_source": "Current accepted project arrays via load_city; no manuscript reads, comparisons or writes",
    }
    write_csv(destination / "diagnostic_parameters.csv", [dict(parameter=key, value=value) for key, value in parameters.items()])
    return 1 if any(row["status"] != "completed" for row in statuses) else 0


if __name__ == "__main__":
    raise SystemExit(main())
