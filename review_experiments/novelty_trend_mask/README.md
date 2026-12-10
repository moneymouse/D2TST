# Chronological trend-word `[MASK]` pilot

This directory implements a **new auxiliary fine-tuning experiment**, not a
reconstruction of the manuscript's separately claimed 2020 fine-tuning corpus.

## What is trained

- The forecast training cutoff is `floor(number_of_days * train_ratio)` from
  the selected city configuration. Only demand/supply dates before that cutoff
  are materialized for auxiliary labels. The final 10% of eligible dates
  `1..cutoff-1` are held out for auxiliary checkpoint selection; no forecast
  validation or test labels are used.
- At station `n`, `R[n,t] = |d[n,t]-s[n,t]| / hypot(d[n,t],s[n,t])`.
  `(d,s)=(0,0)` makes `R` undefined, so a trend row is skipped if its current
  or preceding `R` is undefined. For the macro text, demand and supply are
  first summed across stations, then the same ratio is calculated. A
  non-increasing ratio gets `Advantage=0`; an increasing ratio gets
  `Disadvantage=1`, matching the paper's sign rule.
- The exact event content from `novelty_news_only/data_pipeline.py`'s
  `make_templates(current)` is preserved. `今日的[MASK]信息：` precedes each macro
  event text; `该站点的[MASK]信息：` precedes each station event text. The real
  `tokenizer.mask_token` is substituted, and every tokenized input must contain
  exactly one mask. No demand or supply count is serialized into an event text.
- One DeBERTa-v3-small encoder and one two-class linear head are shared by
  macro and station examples. Every valid date/station row is used once per
  epoch; batches are shuffled. Station rows outnumber macro rows, so both
  aggregate and modality-specific holdout scores are recorded. The best
  checkpoint by overall holdout cross entropy is frozen for feature caching.
- The feature cache contains the final hidden state at `[MASK]`:
  `daily [D,768]`, `point [U,768]`, and `point_indices [D,N]`. This matches
  the existing `CachedEFR` input interface. All-date event texts may be
  encoded with the frozen checkpoint; only training-date labels affect it.

## Run

From the repository root, switch to the experiment directory. The runner
reads the city configuration and dataset from the repository root.

```bash
cd review_experiments/novelty_trend_mask
python run_trend_mask.py audit --city SH --project-root ../..
python run_trend_mask.py train --city SH --project-root ../.. \
  --output results/SH_seed0 \
  --device cuda:0 --seed 0
python run_trend_mask.py cache --city SH --project-root ../.. \
  --output results/SH_seed0 \
  --device cuda:0
```

Repeat with `--city ZZ` and a distinct output path if both cities are being
tested. `train` requires a new output directory; `cache` refuses to overwrite
an existing feature file. Model loading is offline by default; use
`--allow-download` only when the named model is not already cached and model
download is authorized.

`manifest.json` records source file hashes, the training-only demand/supply
slice hash, split and label definitions, counts, hyperparameters, checkpoint
hashes, and limitations. `epochs.csv` records training and holdout metrics.
`cache_manifest.json` records feature hash, shape, truncation counts, and
checkpoint provenance. The cache is `features.npz`.

## Interpretation limits

This pilot uses the current project's Chinese event serialization and a
two-class head on `[MASK]`; it is an MLM-like supervised trend task rather than
a full-vocabulary masked language model. The current event files do not
provide the weather fields described in the paper. Repeated station event
texts can have different trend labels because demand/supply outcomes vary
even when event fields coincide. An actual novelty/necessity claim requires
comparing this cache with a matched structured-feature auxiliary control and
a frozen-encoder control under the **same chronological forecast runner and
seeds**. Auxiliary classification accuracy alone is insufficient.

## Local synthetic checks

```bash
python -m unittest -v test_trend_core.py
```

The local checks cover zero/zero handling, ties, station versus aggregate
labels, date-cutoff splitting, and exactly-one-mask text construction. They do
not verify model training without a PyTorch/Transformers runtime and the
actual project files.
