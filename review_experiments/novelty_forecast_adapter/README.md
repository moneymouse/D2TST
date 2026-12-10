# Matched frozen-feature forecast adapter

`run_experiment.py` runs the same baseline `CachedEFR` forecast architecture,
graph construction, chronological window split, train-only demand/supply
normalization, optimizer, seeds, early stopping, and metric exports as
`补充实验/run_experiment.py`. Only the frozen 768-dimensional event
features change. The three supporting source files (`data_pipeline.py`,
`model_variants.py`, `csv_io.py`) are copied byte-for-byte from that suite.
The adapter never fits an auxiliary trend head or recomputes DeBERTa features.

## Feature cache contract

The producer writes one `.npz` with the original `load_city()` chronological
day order:

| Key | Shape | Meaning |
| --- | --- | --- |
| `daily` | `[D, 768]` | one frozen daily feature per day |
| `point` | `[U, 768]` | frozen station-day feature lookup table |
| `point_indices` | `[D, N]` | zero-based rows of `point` for each day and station |

`U` can differ between branches. The adapter makes no text-deduplication
assumption. An optional `dates` array is checked against `load_city()` dates.
Arrays must be finite and indexes in range. Features are converted to
`float32`; indexes are converted to `int64`.

The adapter auto-detects adjacent `cache_manifest.json`,
`feature_manifest.json`, and `manifest.json`, or takes explicit repeated
`--feature-manifest PATH` arguments. It validates any supplied city, protocol,
split seed, day/node counts, chronological train end, cache SHA-256, and
validation/test-label exclusion flag, then records their hashes. **The NPZ
format alone cannot prove day ordering or which labels were used to fit an
auxiliary encoder.** Cache producers must establish these in their manifests.

## Matched run commands

From the repository root, run the commands after both branches have produced their frozen caches. Use unique
output directories for each branch and seed; keep every other option the same.

```bash
python review_experiments/novelty_forecast_adapter/run_experiment.py \
  --project-root . --city SH --protocol chronological --split-seed 3 \
  --seed 0 --device cuda:0 --variant baseline \
  --point-table-device cpu \
  --feature-branch trend_mask \
  --feature-cache /path/to/trend_mask/features.npz \
  --output /path/to/results/trend_mask/SH_seed0

python review_experiments/novelty_forecast_adapter/run_experiment.py \
  --project-root . --city SH --protocol chronological --split-seed 3 \
  --seed 0 --device cuda:0 --variant baseline \
  --point-table-device cpu \
  --feature-branch structured_aux \
  --feature-cache /path/to/structured_aux/features.npz \
  --output /path/to/results/structured_aux/SH_seed0
```

The branch labels are recorded in each metrics row. `configuration.csv`
contains the cache SHA-256, manifest hashes, source hashes, split and model
settings, and auxiliary train boundary when supplied. `split_indices.csv`
must match byte-for-byte across branches for a given city and split seed.
The example fixes CPU-backed point-table storage in both arms because the
structured lookup table can exceed 500 MB; each batch is transferred to the
model device just before forecasting. `--point-table-device auto` instead
keeps tables under 256 MiB on the model device and uses CPU above that size.
This storage choice does not change forecast parameters or output values but
can affect timing measurements.
`metrics.csv`, `horizon_metrics.csv`, `per_origin_errors.csv`, and the other
diagnostics use the existing suite definitions. A successful full run ends
with `status.csv` containing `completed` or `reduced_budget_completed`.

Forecast training requires the city dataset and a frozen feature cache for the selected branch.
