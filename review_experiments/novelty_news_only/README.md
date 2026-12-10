# News-only TEE ablation

This is an isolated supplementary experiment. It uses the same `current_SH_TEE_architecture`, source configuration, frozen pretrained DeBERTa-v3-small CLS encoder, cached EFR projection, graph/recurrent layers, decoder, window split, metrics, and seeds as the baseline in `补充实验/`. Only the event text changes:

- The daily text retains news titles and removes the shopping-festival flag.
- The station text is empty for every station-day, removing outbreak and risk counts.

`data_pipeline.make_templates(..., "news_only")` already defines these texts. This ablation is **not** the paper's complete trend-word `[MASK]` fine-tuning mechanism and does not test weather-event text conversion. The `configuration.csv` file records these limitations.

## Smoke tests

Run inside `review_experiments/novelty_news_only/` in the experiment environment. Use the target-date-disjoint chronological protocol for the new main comparison; the previous random-window protocol is retained only for reproducing the old runs:

```bash
python run_experiment.py --city SH --variant news_only --seed 0 --split-seed 3 --protocol chronological --device cuda:0 --smoke --output smoke_results/SH_chronological_news_only_seed0
python run_experiment.py --city ZZ --variant news_only --seed 0 --split-seed 3 --protocol chronological --device cuda:1 --smoke --output smoke_results/ZZ_chronological_news_only_seed0
```

After both news-only and late-fusion smoke status files report `smoke_completed`, the isolated `launch_chronological.sh` runs five seeds of chronological late fusion followed by five seeds of chronological news-only for one city. Launch SH and ZZ as separate background queues on the two GPUs. Set `PYTHON_BIN` to override the Python interpreter. The script uses the existing completed-suite runner for `fusion_late`, writes all new outputs under this isolated directory, and records a queue CSV and per-run logs.

The equivalent foreground news-only commands, useful for debugging, are:

```bash
for seed in 0 1 2 3 4; do
  python run_experiment.py --city SH --variant news_only --seed "$seed" --split-seed 3 --protocol chronological --device cuda:0 --output "results/SH_chronological_news_only_seed${seed}" || break
done
```

```bash
for seed in 0 1 2 3 4; do
  python run_experiment.py --city ZZ --variant news_only --seed "$seed" --split-seed 3 --protocol chronological --device cuda:1 --output "results/ZZ_chronological_news_only_seed${seed}" || break
done
```

The runner skips already completed full-run output directories. Compare its per-seed and pooled metrics against the existing `baseline`, `fusion_concat`, and `fusion_late` runs under the same city/protocol/split seed. Do not pool `smoke_results` into full results.
