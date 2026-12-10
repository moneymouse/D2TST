# Trend-supervised structured-event control

This independent control tests whether a downstream benefit comes from converting
structured events into words or from the trend supervision itself. It is a
prospective pilot on the available SH/ZZ files, **not** a reconstruction of the
paper's separate 2020 pretraining corpus. It does not edit the submitted paper,
the existing supplement, or their results.

## Matched comparison

Pair this experiment with `review_experiments/novelty_trend_mask` and run both
feature caches through `review_experiments/novelty_forecast_adapter` with the
same city, chronological split, forecast seeds/configuration, and metrics.

| Design choice | Textual trend condition | This structured control |
| --- | --- | --- |
| News | DeBERTa-v3-small `[MASK]` prompt | Same pretrained DeBERTa and same news titles / prompt preamble |
| Shopping flag | Verbalized in the daily prompt | Binary categorical embedding |
| Outbreak/risk | Verbalized in the station prompt | Two normalized numeric values plus missingness flags |
| Trend targets | City-total and station-level `R_t-R_(t-1)` signs | Identical targets |
| Auxiliary training | All valid examples on earlier training dates | Identical eligible rows, date holdout, row weighting, seed and default optimizer budget |
| Forecasting | Frozen `daily/point/point_indices` cache into CachedEFR | Same 768-dimensional cache contract and forecast adapter |

`R_t = |d_t-s_t| / hypot(d_t,s_t)`. `R_t` is undefined for `(0,0)`; a label
requiring an undefined current or prior ratio is omitted. The city ratio is
computed after summing all stations. Dates `1..train_end-1` are split before
filtering undefined labels: the final `ceil(10%)` calendar dates are auxiliary
holdout, and all dates remain strictly before `train_end`. Macro and station
rows are shuffled together; each example has one binary cross-entropy term.
The overall holdout CE selects the best checkpoint, with modality-specific CE
and accuracy recorded separately. Neither condition uses forecasting validation
or test demand/supply as an auxiliary label.

The default auxiliary budget matches `novelty_trend_mask`: seed 0, AdamW
learning rate `2e-5`, weight decay `0.01`, batch size 16, maximum 5 epochs,
patience 2, macro limit 200 tokens, station limit 64 tokens. The DeBERTa
backbone is trainable in both conditions. This control has additional category
and numeric branch parameters; it therefore matches supervision and update
budget but does **not** exactly match total parameter count. Any performance
difference should be interpreted with that limitation. The current data files
have the shopping flag, outbreak/risk values and news titles; they do not
contain the weather fields described in the paper.

The prompt preambles are the same as the text condition:
`今日的[MASK]信息：` for daily news and `该站点的[MASK]信息：` for the station. Festival and
numeric event values are withheld from these prompts and supplied to the
structured branches. Missing event values are zero-imputed after recording a
missingness bit; means and sample standard deviations are fitted only on
auxiliary **training** dates and saved in the manifest.

## Run

From the repository root, switch to the experiment directory. Use the same
Python environment as the text trend pilot. The runner loads
`microsoft/deberta-v3-small` from the local cache by default. Pass
`--allow-download` to fetch it when needed.

```bash
cd review_experiments/novelty_structured_aux
python run_structured_aux.py audit --project-root ../.. --city SH
python run_structured_aux.py train --project-root ../.. --city SH \
  --seed 0 --split-seed 3 --device cuda:0 \
  --output results/SH_structured_aux_seed0
python run_structured_aux.py cache --project-root ../.. --city SH \
  --device cuda:0 --output results/SH_structured_aux_seed0
```

For a brief functional smoke, use the same reduced arguments in **both**
conditions, for example `--max-epochs 1` and a separate output directory.
Never mix smoke caches with full-run metrics.

The final cache is `results/SH_structured_aux_seed0/features.npz` with keys
`daily [D,768]`, `point [U,768]`, `point_indices [D,N]`. `D` and `N` preserve
the original source date/station order; `U` is the count of unique structured
station feature rows. The adjacent `cache_manifest.json` includes the NPZ
SHA-256, chronology, source hashes through `manifest.json`, shapes, and
auxiliary label counts. The forecast adapter recognizes both manifest files.
The demand/supply provenance hash covers only dates before the training cutoff;
no future demand/supply bytes are read for auxiliary training or its provenance.
If `point` is large, its `--point-table-device auto` mode gathers from CPU when
the table is at least 256 MiB; set `cpu` explicitly for matched timing.

## Local verification

From the repository root:

```bash
python -m pytest -q review_experiments/novelty_structured_aux/tests_structured_control.py
```

The tests cover label parity with `novelty_trend_mask`, chronological cutoff,
training-only normalization, news-only prompts, gradient flow through both
structured branches, and the NPZ feature interface. They use synthetic data.
