#!/usr/bin/env python3
"""Summarize completed supplemental runs into CSV files only.

The script never reads or modifies a manuscript. Only run directories whose
status.csv ends with status=completed are eligible. It has no third-party
dependencies and works with Python 3.8+.

Example:
    python analyze_results.py --results-dir results --baseline baseline
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path


IDENTITY = ("city", "variant", "seed", "split_seed", "protocol", "task", "subset")
GROUP = ("city", "variant", "split_seed", "protocol", "task", "subset")
PAIR_GROUP = ("city", "split_seed", "protocol", "task", "subset")
GRAPH_GROUP = ("city", "variant", "split_seed", "protocol", "branch")
LEGACY_IDENTITY = ("city", "variant", "seed", "split_seed", "protocol", "task")
LEGACY_GROUP = ("city", "variant", "split_seed", "protocol", "task")
LEGACY_METRICS = ("mae", "rmse", "smape", "smape_fraction")
METRICS = ("mae", "rmse", "smape")
STATUS_FIELDS = ("stage", "run", "status", "detail")


def read_csv(path, required=()):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(required).issubset(reader.fieldnames):
            raise ValueError("missing columns: " + ",".join(sorted(set(required) - set(reader.fieldnames or []))))
        rows = [{key: (value or "").strip() for key, value in row.items() if key is not None}
                for row in reader]
    return [row for row in rows if any(row.values())]


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})
    temporary.replace(path)


def finite_number(value, name, minimum=None):
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError("invalid {}: {!r}".format(name, value))
    return result


def positive_count(value):
    number = finite_number(value, "n", 1)
    if number != int(number):
        raise ValueError("n must be an integer")
    return int(number)


def parse_error_values(row, metric_names, allow_empty=False):
    count = finite_number(row["n"], "n", 0 if allow_empty else 1)
    if count != int(count):
        raise ValueError("n must be an integer")
    row["n"] = int(count)
    valid_smape = finite_number(row.get("smape_n", row["n"]), "smape_n", 0)
    if valid_smape != int(valid_smape) or valid_smape > row["n"]:
        raise ValueError("smape_n must be an integer between 0 and n")
    row["smape_n"] = int(valid_smape)
    if row["n"] == 0:
        if any(row[name] not in ("", None) for name in metric_names):
            raise ValueError("all metrics must be empty when n=0")
        for name in metric_names:
            row[name] = None
        row["metric_status"] = "no_observations"
        return
    row["metric_status"] = "ok"
    for name in metric_names:
        if name == "smape" and row["smape_n"] == 0:
            if row[name] not in ("", None):
                raise ValueError("smape must be empty when smape_n=0")
            row[name] = None
        else:
            row[name] = finite_number(row[name], name, 0)
    if row.get("smape") is not None and row["smape"] > 200.000001:
        raise ValueError("smape must use percent units in [0,200]")


def key_of(row, fields):
    return tuple(row[field] for field in fields)


def as_record(fields, values):
    return dict(zip(fields, values))


def emit_status(statuses, stage, run, status, detail):
    statuses.append(dict(stage=stage, run=str(run), status=status, detail=detail))


def stable_rng(seed, identity):
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big") ^ seed)


def percentile(values, q):
    ordered = sorted(values)
    point = (len(ordered) - 1) * q
    low = int(math.floor(point))
    high = int(math.ceil(point))
    return ordered[low] + (ordered[high] - ordered[low]) * (point - low)


def average_ranks(values):
    """Average ranks for ties; used when scipy is unavailable (or unnecessary)."""
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for offset in range(start, end):
            ranks[ordered[offset]] = rank
        start = end
    return ranks


def pearson(left, right):
    if len(left) != len(right) or len(left) < 3:
        return None
    left_mean, right_mean = statistics.mean(left), statistics.mean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(sum(value * value for value in left_centered)
                            * sum(value * value for value in right_centered))
    if denominator == 0:
        return None
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left_centered, right_centered)) / denominator))


def spearman(left, right):
    return pearson(average_ranks(left), average_ranks(right))


def top_indices(values, labels, k):
    return set(sorted(range(len(values)), key=lambda i: (-values[i], labels[i]))[:k])


def infer_context(row, metrics, fields):
    """Resolve missing fields only when run metadata makes them unambiguous."""
    matches = [metric for metric in metrics
               if all(not row.get(field) or row[field] == metric[field]
                      for field in IDENTITY if field in row)]
    if not matches:
        raise ValueError("row does not match this run's metrics identity")
    for field in fields:
        if not row.get(field):
            candidates = {metric[field] for metric in matches}
            if len(candidates) != 1:
                raise ValueError("ambiguous missing " + field)
            row[field] = candidates.pop()
    return row


def load_runs(results_dir, output_dir, statuses):
    metric_rows, origin_rows, graph_rows, run_rows = [], [], [], []
    status_paths = sorted(results_dir.rglob("status.csv"))
    for status_path in status_paths:
        if output_dir == status_path.parent or output_dir in status_path.parents:
            continue
        run = str(status_path.parent.relative_to(results_dir))
        try:
            rows = read_csv(status_path, ("status",))
            if not rows or rows[-1]["status"].lower() != "completed":
                emit_status(statuses, "load", run, "skipped_not_completed", "Final status is not completed.")
                continue
            metrics = read_csv(status_path.parent / "metrics.csv", IDENTITY + METRICS + ("n",))
            if not metrics:
                raise ValueError("completed run has no metric rows")
            seen = set()
            for row in metrics:
                if any(not row[field] for field in IDENTITY):
                    raise ValueError("blank metric identity field")
                identity = key_of(row, IDENTITY)
                if identity in seen:
                    raise ValueError("duplicate metric identity in run: " + repr(identity))
                seen.add(identity)
                parse_error_values(row, METRICS, allow_empty=True)
                row["run"] = run
            metric_rows.extend(metrics)
            run_rows.append(dict(run=run, status="completed", metric_rows=len(metrics)))
            emit_status(statuses, "load", run, "included", "Validated completed run metrics.")
        except (OSError, ValueError, KeyError, TypeError) as error:
            emit_status(statuses, "load", run, "invalid_completed_run", str(error))
            continue

        origin_path = status_path.parent / "per_origin_errors.csv"
        if origin_path.exists():
            try:
                origins = read_csv(origin_path, ("city", "variant", "seed", "protocol", "origin", "task", "mae", "mse", "smape", "n"))
                seen = set()
                for row in origins:
                    # An omitted subset explicitly means all; no accidental use
                    # of event-subset aggregate metrics is permitted.
                    row.setdefault("subset", "all")
                    infer_context(row, metrics, ("split_seed", "subset"))
                    identity = key_of(row, IDENTITY) + (row["origin"],)
                    if not row["origin"] or identity in seen:
                        raise ValueError("empty or duplicate per-origin identity")
                    seen.add(identity)
                    parse_error_values(row, ("mae", "mse", "smape"))
                    row["run"] = run
                origin_rows.extend(origins)
            except (OSError, ValueError, KeyError, TypeError) as error:
                emit_status(statuses, "origins", run, "invalid_origins", str(error))
        else:
            emit_status(statuses, "origins", run, "missing_origins", "Paired temporal analysis unavailable for this run.")

        graph_path = status_path.parent / "graph_nodes.csv"
        if graph_path.exists():
            try:
                graphs = read_csv(graph_path, ("city", "variant", "seed", "branch", "node", "score", "risk_total", "outbreak_total", "volume"))
                seen = set()
                for row in graphs:
                    infer_context(row, metrics, ("split_seed", "protocol"))
                    identity = key_of(row, GRAPH_GROUP) + (row["seed"], row["node"])
                    if not row["node"] or identity in seen:
                        raise ValueError("empty or duplicate graph-node identity")
                    seen.add(identity)
                    for name in ("score", "risk_total", "outbreak_total", "volume"):
                        row[name] = finite_number(row[name], name)
                    row["run"] = run
                graph_rows.extend(graphs)
            except (OSError, ValueError, KeyError, TypeError) as error:
                emit_status(statuses, "graphs", run, "invalid_graph_nodes", str(error))
    if not status_paths:
        emit_status(statuses, "load", "", "no_status_files", "No run status.csv files were found.")

    # Two completed directories for the same model/seed must not increase seed_n.
    # Exclude ambiguous identities instead of choosing a result by filesystem order.
    by_identity = defaultdict(list)
    for row in metric_rows:
        by_identity[key_of(row, IDENTITY)].append(row)
    duplicate_identities = {identity for identity, rows in by_identity.items() if len(rows) != 1}
    for identity in sorted(duplicate_identities):
        emit_status(statuses, "deduplication", "", "duplicate_seed_excluded", repr(identity))
    metric_rows = [row for row in metric_rows if key_of(row, IDENTITY) not in duplicate_identities]
    eligible_identities = {key_of(row, IDENTITY) for row in metric_rows}
    origin_rows = [row for row in origin_rows if key_of(row, IDENTITY) in eligible_identities]
    eligible_graphs = {key_of(row, ("city", "variant", "seed", "split_seed", "protocol")) for row in metric_rows}
    graph_rows = [row for row in graph_rows
                  if key_of(row, ("city", "variant", "seed", "split_seed", "protocol")) in eligible_graphs]
    return metric_rows, origin_rows, graph_rows, run_rows


def summarize_metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[key_of(row, GROUP)].append(row)
    results = []
    for identity, values in sorted(groups.items()):
        result = as_record(GROUP, identity)
        observed = [row for row in values if row["n"] > 0]
        group_status = "ok" if len(observed) >= 2 else "single_seed_descriptive_only"
        if not observed:
            group_status = "no_observations"
        elif len(observed) != len(values):
            group_status = "partial_no_observations;" + group_status
        result.update(seed_n=len(observed), completed_seed_n=len(values),
                      seeds=";".join(sorted(row["seed"] for row in values)),
                      observed_seeds=";".join(sorted(row["seed"] for row in observed)),
                      n_min=min(row["n"] for row in values), n_max=max(row["n"] for row in values),
                      status=group_status)
        for metric in METRICS:
            valid_values = [row[metric] for row in values if row[metric] is not None]
            result[metric + "_seed_n"] = len(valid_values)
            result[metric + "_mean"] = statistics.mean(valid_values) if valid_values else None
            result[metric + "_std"] = statistics.stdev(valid_values) if len(valid_values) >= 2 else None
        results.append(result)
    return results


def summarize_legacy_metrics(results_dir, runs, metrics, statuses):
    """Keep source mean-of-batch metrics separate from pooled/origin errors."""
    eligible = {(row["run"], key_of(row, LEGACY_IDENTITY)) for row in metrics if row["subset"] == "all"}
    legacy_rows = []
    for run in runs:
        path = results_dir / run["run"] / "legacy_current_metrics.csv"
        if not path.exists():
            emit_status(statuses, "legacy_metrics", run["run"], "missing_legacy_metrics",
                        "Source batch-mean metrics unavailable; pooled metrics remain separate.")
            continue
        try:
            rows = read_csv(path, LEGACY_IDENTITY + LEGACY_METRICS + ("n", "batches", "aggregation"))
            if not rows:
                raise ValueError("legacy metrics file contains no rows")
            identities = set()
            for row in rows:
                identity = key_of(row, LEGACY_IDENTITY)
                if (run["run"], identity) not in eligible:
                    raise ValueError("legacy row does not match an eligible pooled all-subset model/seed/task identity")
                if identity in identities:
                    raise ValueError("duplicate legacy model/seed/task identity")
                identities.add(identity)
                if row["aggregation"] != "mean_of_complete_batch_metrics":
                    raise ValueError("unexpected legacy aggregation; cannot mix it with source batch means")
                row["n"] = positive_count(row["n"])
                row["batches"] = positive_count(row["batches"])
                for name in ("mae", "rmse"):
                    row[name] = finite_number(row[name], name, 0)
                smape_missing = row["smape"] == "" and row["smape_fraction"] == ""
                if smape_missing:
                    if row.get("metric_status") != "undefined_masked_smape":
                        raise ValueError("empty legacy sMAPE requires metric_status=undefined_masked_smape")
                    row["smape"] = row["smape_fraction"] = None
                else:
                    row["smape"] = finite_number(row["smape"], "smape", 0)
                    row["smape_fraction"] = finite_number(row["smape_fraction"], "smape_fraction", 0)
                    if row["smape"] > 200.000001 or row["smape_fraction"] > 2.00000001:
                        raise ValueError("legacy sMAPE must be percent [0,200], with fraction [0,2]")
                    if not math.isclose(row["smape"], 100 * row["smape_fraction"], rel_tol=1e-6, abs_tol=1e-8):
                        raise ValueError("legacy smape and smape_fraction units disagree")
                row["run"] = run["run"]
            legacy_rows.extend(rows)
        except (OSError, ValueError, KeyError, TypeError) as error:
            emit_status(statuses, "legacy_metrics", run["run"], "invalid_legacy_metrics", str(error))

    by_identity = defaultdict(list)
    for row in legacy_rows:
        by_identity[key_of(row, LEGACY_IDENTITY)].append(row)
    groups = defaultdict(list)
    for identity, rows in sorted(by_identity.items()):
        if len(rows) != 1:
            emit_status(statuses, "legacy_metrics", "", "duplicate_legacy_seed_excluded", repr(identity))
            continue
        groups[key_of(rows[0], LEGACY_GROUP)].append(rows[0])
    summary = []
    for identity, rows in sorted(groups.items()):
        result = as_record(LEGACY_GROUP, identity)
        result.update(seed_n=len(rows), seeds=";".join(sorted(row["seed"] for row in rows)),
                      n_min=min(row["n"] for row in rows), n_max=max(row["n"] for row in rows),
                      batches_min=min(row["batches"] for row in rows), batches_max=max(row["batches"] for row in rows),
                      aggregation="mean_of_complete_batch_metrics",
                      status="ok" if len(rows) >= 2 else "single_seed_descriptive_only")
        for name in LEGACY_METRICS:
            valid = [row[name] for row in rows if row[name] is not None]
            result[name + "_seed_n"] = len(valid)
            result[name + "_mean"] = statistics.mean(valid) if valid else None
            result[name + "_std"] = statistics.stdev(valid) if len(valid) >= 2 else None
        if result["smape_seed_n"] < len(rows):
            result["status"] += ";undefined_masked_smape_in_some_seeds"
        summary.append(result)
    return summary


def sort_origins(origins):
    """Reject opaque identifiers whose chronological order cannot be established."""
    try:
        ordered = sorted(origins, key=lambda value: float(value))
        coordinates = [finite_number(value, "origin") for value in ordered]
        kind = "numeric_origin"
    except ValueError:
        try:
            dates = {value: datetime.fromisoformat(value.replace("Z", "+00:00")) for value in origins}
            ordered = sorted(origins, key=dates.get)
            coordinates = [(dates[value] - dates[ordered[0]]).total_seconds() for value in ordered]
            kind = "iso_datetime"
        except (ValueError, TypeError):
            raise ValueError("origins must be numeric indices or ISO dates/timestamps")
    deltas = [b - a for a, b in zip(coordinates, coordinates[1:])]
    if any(delta <= 0 or not math.isclose(delta, deltas[0], rel_tol=1e-8, abs_tol=1e-8) for delta in deltas):
        raise ValueError("matched origins are not regularly spaced; blocks would cross gaps")
    return ordered, kind


def weighted_metric(values, counts, indices, metric):
    total_n = sum(counts[index] for index in indices)
    if total_n == 0:
        return None
    estimate = sum(values[index] * counts[index] for index in indices if counts[index]) / total_n
    return math.sqrt(estimate) if metric == "rmse" else estimate


def paired_temporal_analysis(metrics, origins, args):
    variants_by_group = defaultdict(lambda: defaultdict(set))
    for row in metrics:
        seeds = variants_by_group[key_of(row, PAIR_GROUP)][row["variant"]]
        if row["n"] > 0:
            seeds.add(row["seed"])
    origin_index = defaultdict(dict)
    ambiguous = set()
    for row in origins:
        identity = key_of(row, IDENTITY)
        if row["origin"] in origin_index[identity]:
            ambiguous.add(identity)
        origin_index[identity][row["origin"]] = row
    results = []
    for identity, variants in sorted(variants_by_group.items()):
        for candidate in sorted(set(variants) - {args.baseline}):
            context = as_record(PAIR_GROUP, identity)
            base = dict(context, candidate=candidate, baseline=args.baseline,
                        difference_direction="candidate_minus_baseline;negative_favors_candidate",
                        ci_scope="conditional_on_common_seed_trained_models;time_origin_uncertainty",
                        method="paired_circular_moving_block_percentile_bootstrap",
                        block_len=args.block_len, bootstrap_replicates=args.bootstrap,
                        confidence_level=0.95, seed_n=0, origin_n=0,
                        status="ok", detail="", multiplicity="not_adjusted;exploratory")
            if args.baseline not in variants:
                base.update(status="missing_baseline", detail="No completed matching baseline group.")
                results.extend(dict(base, metric=metric) for metric in METRICS)
                continue
            if not variants[candidate] or not variants[args.baseline]:
                base.update(status="no_observations", detail="Candidate or baseline has no observed elements in this subset.")
                results.extend(dict(base, metric=metric) for metric in METRICS)
                continue
            metric_seeds = variants[candidate] & variants[args.baseline]
            common_seeds = []
            pair_maps = {}
            for seed in sorted(metric_seeds):
                lookup = {}
                for variant in (candidate, args.baseline):
                    record = dict(context, variant=variant, seed=seed)
                    lookup[variant] = key_of(record, IDENTITY)
                if all(key not in ambiguous and origin_index.get(key) for key in lookup.values()):
                    common_seeds.append(seed)
                    pair_maps[seed] = {variant: origin_index[key] for variant, key in lookup.items()}
            base.update(seed_n=len(common_seeds), seeds=";".join(common_seeds),
                        matching_metric_seed_n=len(metric_seeds))
            if len(common_seeds) < args.min_common_seeds:
                base.update(status="insufficient_common_seeds",
                            detail="Need at least {} seeds with complete, unambiguous paired origin files.".format(args.min_common_seeds))
                results.extend(dict(base, metric=metric) for metric in METRICS)
                continue
            all_maps = [pair_maps[seed][variant] for seed in common_seeds for variant in (candidate, args.baseline)]
            common_origins = set.intersection(*(set(mapping) for mapping in all_maps))
            base.update(origin_n=len(common_origins),
                        origin_union_n=len(set.union(*(set(mapping) for mapping in all_maps))))
            if len(common_origins) < max(2 * args.block_len, 2):
                base.update(status="insufficient_common_origins",
                            detail="Need at least max(2*block_len,2) common chronological origins.")
                results.extend(dict(base, metric=metric) for metric in METRICS)
                continue
            try:
                ordered_origins, ordering = sort_origins(common_origins)
            except ValueError as error:
                base.update(status="unknown_origin_order", detail=str(error))
                results.extend(dict(base, metric=metric) for metric in METRICS)
                continue
            base["origin_order"] = ordering
            if any(len({mapping[origin]["n"] for mapping in all_maps}) != 1 for origin in ordered_origins):
                base.update(status="mismatched_origin_counts", detail="The paired models/seeds do not evaluate the same number of elements per origin.")
                results.extend(dict(base, metric=metric) for metric in METRICS)
                continue
            counts = {metric: [all_maps[0][origin]["smape_n" if metric == "smape" else "n"]
                               for origin in ordered_origins] for metric in METRICS}
            invalid_smape_counts = any(len({mapping[origin]["smape_n"] for mapping in all_maps}) != 1
                                       for origin in ordered_origins)
            estimates = {}
            for variant in (candidate, args.baseline):
                estimates[variant] = {}
                for metric in METRICS:
                    source_metric = "mse" if metric == "rmse" else metric
                    estimates[variant][metric] = [statistics.mean(pair_maps[seed][variant][origin][source_metric]
                                                                  for seed in common_seeds)
                                                   if all(pair_maps[seed][variant][origin][source_metric] is not None
                                                          for seed in common_seeds) else None
                                                   for origin in ordered_origins]
            size = len(ordered_origins)
            indices = list(range(size))
            bootstrap_differences = {metric: [] for metric in METRICS}
            rng = stable_rng(args.rng_seed, [identity, candidate, args.baseline, "time_bootstrap"])
            for unused in range(args.bootstrap):
                sample = []
                for unused_block in range(int(math.ceil(size / args.block_len))):
                    start = rng.randrange(size)
                    sample.extend((start + offset) % size for offset in range(args.block_len))
                sample = sample[:size]
                for metric in METRICS:
                    if metric == "smape" and invalid_smape_counts:
                        continue
                    candidate_value = weighted_metric(estimates[candidate][metric], counts[metric], sample, metric)
                    baseline_value = weighted_metric(estimates[args.baseline][metric], counts[metric], sample, metric)
                    if candidate_value is not None and baseline_value is not None:
                        bootstrap_differences[metric].append(candidate_value - baseline_value)
            for metric in METRICS:
                if metric == "smape" and invalid_smape_counts:
                    results.append(dict(base, metric=metric, status="mismatched_smape_counts",
                                        detail="Valid nonzero-target sMAPE counts differ across paired models/seeds."))
                    continue
                candidate_estimate = weighted_metric(estimates[candidate][metric], counts[metric], indices, metric)
                baseline_estimate = weighted_metric(estimates[args.baseline][metric], counts[metric], indices, metric)
                if len(bootstrap_differences[metric]) != args.bootstrap:
                    results.append(dict(base, metric=metric, candidate_estimate=candidate_estimate,
                                        baseline_estimate=baseline_estimate, status="undefined_metric_bootstrap_samples",
                                        detail="Some bootstrap samples contain no valid targets; no CI is reported."))
                    continue
                results.append(dict(base, metric=metric, candidate_estimate=candidate_estimate,
                                    baseline_estimate=baseline_estimate, difference=candidate_estimate - baseline_estimate,
                                    ci_low=percentile(bootstrap_differences[metric], 0.025),
                                    ci_high=percentile(bootstrap_differences[metric], 0.975),
                                    detail="Each origin error is averaged over matched seeds before time-block resampling; RMSE uses pooled MSE. No seed-uncertainty inference or p-value is claimed."))
    return results


def graph_reference_analysis(graphs, args, statuses):
    grouped = defaultdict(list)
    for row in graphs:
        grouped[key_of(row, GRAPH_GROUP) + (row["seed"],)].append(row)
    association_rows, stability_rows = [], []
    eligible = defaultdict(dict)
    for identity, rows in sorted(grouped.items()):
        context = as_record(GRAPH_GROUP + ("seed",), identity)
        labels = [row["node"] for row in rows]
        if len(set(labels)) != len(labels):
            emit_status(statuses, "graphs", "", "duplicate_graph_seed_excluded", repr(identity))
            continue
        eligible[identity[:-1]][identity[-1]] = {row["node"]: row for row in rows}
        scores = [row["score"] for row in rows]
        score_ranks = average_ranks(scores)
        n = len(rows)
        k = max(1, int(math.ceil(n * args.top_fraction)))
        top_score = top_indices(scores, labels, k)
        for reference in ("risk_total", "outbreak_total", "volume"):
            values = [row[reference] for row in rows]
            reference_ranks = average_ranks(values)
            rho = pearson(score_ranks, reference_ranks)
            output = dict(context, reference=reference, node_n=n, top_k=k,
                          top_fraction_requested=args.top_fraction, spearman=rho,
                          permutation_replicates=args.permutations,
                          permutation_alternative="greater;positive_association_or_overlap",
                          multiplicity="not_adjusted;exploratory",
                          ties="average_rank;same_score_top_k_broken_by_node_id",
                          reference_scope=";".join(sorted({row.get("reference_scope", "unspecified") for row in rows})),
                          status="ok")
            if rho is None:
                output["status"] = "insufficient_nodes_or_constant_score_or_reference"
                association_rows.append(output)
                continue
            top_reference = top_indices(values, labels, k)
            observed_overlap = len(top_score & top_reference) / float(k)
            reference_top_cutoff = sorted(values, reverse=True)[k - 1]
            output.update(top_overlap=observed_overlap, random_expected_top_overlap=k / float(n),
                          top_reference_cutoff=reference_top_cutoff,
                          tied_at_reference_cutoff=sum(value == reference_top_cutoff for value in values))
            correlation_exceedances, overlap_exceedances, overlap_sum = 0, 0, 0.0
            rng = stable_rng(args.rng_seed, [identity, reference, "graph_permutation"])
            for unused in range(args.permutations):
                permutation = list(range(n))
                rng.shuffle(permutation)
                permuted_ranks = [reference_ranks[index] for index in permutation]
                permuted_values = [values[index] for index in permutation]
                if pearson(score_ranks, permuted_ranks) >= rho - 1e-12:
                    correlation_exceedances += 1
                permuted_top = top_indices(permuted_values, labels, k)
                permuted_overlap = len(top_score & permuted_top) / float(k)
                overlap_sum += permuted_overlap
                if permuted_overlap >= observed_overlap - 1e-12:
                    overlap_exceedances += 1
            output["random_expected_top_overlap"] = overlap_sum / args.permutations
            output["spearman_permutation_p"] = (correlation_exceedances + 1.0) / (args.permutations + 1.0)
            output["top_overlap_permutation_p"] = (overlap_exceedances + 1.0) / (args.permutations + 1.0)
            association_rows.append(output)

    for identity, seeded_graphs in sorted(eligible.items()):
        context = as_record(GRAPH_GROUP, identity)
        if len(seeded_graphs) < 2:
            stability_rows.append(dict(context, seed_a=next(iter(seeded_graphs)),
                                       status="insufficient_seeds", detail="Need at least two graph seeds."))
            continue
        for seed_a, seed_b in itertools.combinations(sorted(seeded_graphs), 2):
            left, right = seeded_graphs[seed_a], seeded_graphs[seed_b]
            labels = sorted(set(left) & set(right))
            output = dict(context, seed_a=seed_a, seed_b=seed_b, common_node_n=len(labels),
                          node_union_n=len(set(left) | set(right)),
                          top_fraction_requested=args.top_fraction, status="ok",
                          detail="Descriptive seed-pair stability; seed pairs are not independent samples.")
            if len(labels) < 3:
                output["status"] = "insufficient_common_nodes"
                stability_rows.append(output)
                continue
            left_scores = [left[label]["score"] for label in labels]
            right_scores = [right[label]["score"] for label in labels]
            rho = spearman(left_scores, right_scores)
            if rho is None:
                output["status"] = "constant_node_scores"
            else:
                k = max(1, int(math.ceil(len(labels) * args.top_fraction)))
                left_top = top_indices(left_scores, labels, k)
                right_top = top_indices(right_scores, labels, k)
                output.update(spearman=rho, top_k=k, top_overlap=len(left_top & right_top) / float(k),
                              top_jaccard=len(left_top & right_top) / float(len(left_top | right_top)))
            stability_rows.append(output)
    return association_rows, stability_rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default: RESULTS_DIR/analysis")
    parser.add_argument("--baseline", default="baseline", help="Exact full/reference model variant label")
    parser.add_argument("--block-len", type=int, default=7, help="Number of consecutive origins per bootstrap block")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--rng-seed", type=int, default=20260922)
    parser.add_argument("--min-common-seeds", type=int, default=2)
    parser.add_argument("--top-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not args.results_dir.is_dir():
        parser.error("--results-dir must be an existing directory")
    if args.block_len < 1 or args.bootstrap < 100 or args.permutations < 100:
        parser.error("block-len >= 1, bootstrap >= 100 and permutations >= 100 are required")
    if args.min_common_seeds < 2:
        parser.error("min-common-seeds must be >= 2; one-seed results remain descriptive")
    if not 0 < args.top_fraction < 1:
        parser.error("top-fraction must be between 0 and 1")
    args.results_dir = args.results_dir.resolve()
    args.output_dir = (args.output_dir or args.results_dir / "analysis").resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    statuses = []
    metrics, origins, graphs, runs = load_runs(args.results_dir, args.output_dir, statuses)
    summary = summarize_metrics(metrics)
    legacy_summary = summarize_legacy_metrics(args.results_dir, runs, metrics, statuses)
    paired = paired_temporal_analysis(metrics, origins, args)
    associations, stability = graph_reference_analysis(graphs, args, statuses)
    output = args.output_dir
    write_csv(output / "completed_runs.csv", ("run", "status", "metric_rows"), runs)
    write_csv(output / "collected_metrics.csv", ("run",) + IDENTITY + METRICS + ("n", "smape_n", "metric_status"), metrics)
    write_csv(output / "metrics_summary.csv", GROUP + ("seed_n", "completed_seed_n", "seeds", "observed_seeds", "n_min", "n_max")
              + tuple(name + suffix for name in METRICS for suffix in ("_mean", "_std", "_seed_n")) + ("status",), summary)
    write_csv(output / "legacy_metrics_summary.csv", LEGACY_GROUP + (
        "aggregation", "seed_n", "seeds", "n_min", "n_max", "batches_min", "batches_max")
        + tuple(name + suffix for name in LEGACY_METRICS for suffix in ("_mean", "_std", "_seed_n"))
        + ("status",), legacy_summary)
    write_csv(output / "paired_temporal_bootstrap.csv", PAIR_GROUP + (
        "candidate", "baseline", "metric", "candidate_estimate", "baseline_estimate", "difference", "ci_low", "ci_high",
        "confidence_level", "seed_n", "seeds", "matching_metric_seed_n", "origin_n", "origin_union_n", "origin_order",
        "block_len", "bootstrap_replicates", "method", "ci_scope", "difference_direction", "multiplicity", "status", "detail"), paired)
    write_csv(output / "graph_reference_analysis.csv", GRAPH_GROUP + ("seed", "reference", "node_n", "spearman",
        "spearman_permutation_p", "top_k", "top_fraction_requested", "top_overlap", "random_expected_top_overlap",
        "top_overlap_permutation_p", "top_reference_cutoff", "tied_at_reference_cutoff", "permutation_replicates",
        "permutation_alternative", "multiplicity", "ties", "reference_scope", "status"), associations)
    write_csv(output / "graph_seed_stability.csv", GRAPH_GROUP + ("seed_a", "seed_b", "common_node_n", "node_union_n",
        "spearman", "top_k", "top_fraction_requested", "top_overlap", "top_jaccard", "status", "detail"), stability)
    write_csv(output / "analysis_status.csv", STATUS_FIELDS, statuses)
    parameters = [{"parameter": name, "value": str(value)} for name, value in vars(args).items()]
    parameters.extend([
        dict(parameter="inclusion", value="Only valid metrics from status.csv final status=completed; duplicate model/seed identities excluded."),
        dict(parameter="summary_std", value="Sample standard deviation, ddof=1; empty for one seed."),
        dict(parameter="empty_subsets", value="n=0 rows retained with no_observations and blank metrics; seed_n counts seeds with observations, completed_seed_n also counts empty subsets."),
        dict(parameter="legacy_metrics", value="legacy_metrics_summary.csv summarizes only legacy_current_metrics.csv mean_of_complete_batch_metrics across completed seeds, separately from pooled metrics. Undefined sMAPE stays blank, with metric-specific seed_n; never used for origin bootstrap."),
        dict(parameter="paired_ci", value="95% percentile interval over circular moving blocks of ordered origins, conditional on common trained seed models; no paired p-values."),
        dict(parameter="origin_weighting", value="Average each origin error over common seeds; MAE/MSE weighted by n, masked sMAPE by smape_n. RMSE=sqrt(pooled MSE)."),
        dict(parameter="smape", value="Current nonzero-target masked sMAPE in percent [0,200]; smape_n must be supplied for exact weighting (legacy files without it assume n)."),
        dict(parameter="graph_permutation", value="100% node label permutations, positive one-sided association/overlap; p=(exceedances+1)/(permutations+1), exploratory, no multiplicity adjustment."),
        dict(parameter="graph_top_k_ties", value="Exact ceil(top_fraction*node_n) nodes; score descending then node ID ascending. Ties can affect overlap; cutoff tie count reported."),
        dict(parameter="manuscript_access", value="No manuscript inputs, reads, writes, or comparisons."),
    ])
    write_csv(output / "analysis_parameters.csv", ("parameter", "value"), parameters)
    # Commit a complete output generation last. A partial analysis must never
    # inherit a previous generation's successful audit status.
    artifacts = ("completed_runs.csv", "collected_metrics.csv", "metrics_summary.csv",
                 "legacy_metrics_summary.csv", "paired_temporal_bootstrap.csv",
                 "graph_reference_analysis.csv", "graph_seed_stability.csv",
                 "analysis_status.csv", "analysis_parameters.csv")
    generation = datetime.utcnow().isoformat() + "Z"
    write_csv(output / "analysis_complete.csv", ("artifact", "sha256", "size_bytes", "run_count", "generation_utc"),
              [dict(artifact=name, sha256=hashlib.sha256((output/name).read_bytes()).hexdigest(),
                    size_bytes=(output/name).stat().st_size, run_count=len(runs), generation_utc=generation)
               for name in artifacts])
    print("CSV analysis written to {} ({} completed runs, {} metric rows, {} summary groups).".format(
        output, len(runs), len(metrics), len(summary)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
