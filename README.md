# D2TST

D2TST contains experiments for forecasting purchase demand and delivery supply in Shanghai and Zhengzhou. It builds on *MulSTE: A Multi-view Spatio-temporal Learning Framework with Heterogeneous Event Fusion for Demand-supply Prediction* ([paper](https://doi.org/10.1145/3637528.3672030)).

| Code | Purpose |
| --- | --- |
| [MulSTE_train.py](MulSTE_train.py) | Shanghai training and evaluation with text-encoded events |
| [MulSTE_train_zz.py](MulSTE_train_zz.py) | Zhengzhou training and evaluation with the original news-BERT model |
| [Supplementary experiments](补充实验/) | Forecasting variants, fusion ablations and chronological evaluation |
| [Review experiments](review_experiments/) | News-only, trend-mask and structured controls, plus the frozen-feature forecast adapter |

## Setup

The training and review runners were tested on Linux with Python 3.9.23, PyTorch 2.0.1 and Transformers 4.44.2. The supplementary runners use Linux file locking. Run the following commands from the repository root in an activated Python 3.9 environment.

```bash
python -m pip install -r requirements.txt
```

## Checks with synthetic inputs

These commands exercise the trend labels and model variants without the city data or pretrained weights. The first check only requires NumPy. The second includes a forward pass, backpropagation and model reload.

```bash
python -m unittest discover -s review_experiments/novelty_trend_mask -p test_trend_core.py
python 补充实验/tests_model_variants.py --project-root .
```

## Experiments with city data

Supply the city arrays, graphs and event files listed in [config/data.conf](config/data.conf) and [config/data_zz.conf](config/data_zz.conf). These inputs and the trained weights are distributed separately from this source repository. The main runners also expect the Chinese BERT tokenizer and weights in `model/pre_trained_bert/chinese-macbert-base/` and a matching trusted `fine-tuned-bert.model` in `model/fine_tuned_bert/`. The [fine-tuning notebook](model/fine_tuned_bert/Model_Fine_Tuning.ipynb) uses the labeled news file. The Shanghai event encoder and the text-based supplementary experiments use `microsoft/deberta-v3-small`; cache this model before running offline.

To run the city training and evaluation pipelines with their default configurations:

```bash
python MulSTE_train.py --config config/data.conf
python MulSTE_train_zz.py --config config/data_zz.conf
```

To evaluate a previously trained Shanghai forecasting checkpoint, supply its path with `--checkpoint`. To check the supplementary pipelines on a small number of windows, use a fresh output directory for each run:

```bash
python 补充实验/run_experiment.py --city SH --variant baseline --protocol chronological --seed 0 --device cpu --cpu-threads 2 --batch-size 1 --smoke --output runs/sh-baseline
python review_experiments/novelty_news_only/run_experiment.py --city ZZ --variant news_only --protocol chronological --seed 0 --device cpu --cpu-threads 2 --batch-size 1 --smoke --output runs/zz-news-only
```

Each smoke run performs one epoch and writes loss, test metrics and `status.csv` under its output directory. Full training uses the configured split, batch size and epoch budget.
