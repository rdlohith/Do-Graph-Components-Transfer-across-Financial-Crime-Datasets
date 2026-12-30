# Do Graph Components Transfer across Financial-Crime Datasets?

Code, prepared data and result files for the paper "Do Graph Components Transfer across Financial-Crime Datasets? An
Inductive Evaluation of Message Passing and Gated Attention on Money Laundering and Card Fraud" by Lohith R D and
Shaila SG.

The study runs one ablation ladder (message passing, structural node profiles, attention gated on structural or
behavioural profiles) on IBM AMLworld HI-Small and LI-Small, IBM TabFormer, Elliptic Bitcoin and a synthetic negative
control. All models receive the same inputs, are scored inductively on later transactions at natural prevalence, and are
compared over ten seeds with a bootstrap that resamples cards, entities or time steps.

All results are listed in [RESULTS.md](RESULTS.md).

## Layout

    code/       data preparation, models, experiments and statistics
    results/    one JSON line per training run (`runs/EXPERIMENT/DATASET.jsonl`), the tuned parameters and the statistics
    figures/    figures of the paper
    data/       sources and licences of the datasets; raw files go here
    cache/      prepared datasets and test scores (not tracked)

| File | Content |
|---|---|
| `bundles.py` | builds the splits, graphs and node profiles of every dataset, and the rolling windows |
| `nets.py`, `train.py` | the ladder (MLP, GCN, GIN, GraphSAGE, SAGE-dir, GAT and the gated models) and its training loop |
| `boost.py` | XGBoost with the same inputs, with patterns and with recent transactions, default and tuned |
| `recent.py` | the summary of recent transactions for XGBoost, and address histories for Elliptic |
| `graph_recent.py` | models of the ladder that also read this summary |
| `patterns_input.py`, `patterns.py` | streaming subgraph-pattern features (Graph Feature Preprocessor) |
| `deep.py` | TabM and a transformer over the recent transactions of both endpoints, alone and with the patterns |
| `txgnn.py` | GNN over individual transactions with edge attributes, reverse messages and port numbers |
| `daily.py`, `daily_cards.py` | the ladder with a graph that is refreshed every day from past transactions, on AMLworld and on TabFormer; `daily_cards.py --frozen` keeps the training but scores with the frozen graph |
| `leak.py`, `future.py` | positive controls: a deliberate label leak, and unlabelled later transactions, in the negative-control dataset |
| `tune.py` | 30-trial search for the neural models |
| `cost.py` | training time and model size |
| `inference.py`, `analyse.py`, `analyse_more.py` | cluster-and-seed bootstrap, Holm's adjustment and the paper's comparisons |
| `make_results.py`, `make_figures.py` | `RESULTS.md` and the figures from the result files |
| `test_*.py` | layers against PyTorch Geometric; histories, their summary and daily graphs against look-ahead; `test_future.py` recomputes the histories of 500 test rows per dataset without any later transaction |

## Setup

Python 3.14 and a CUDA GPU with 8 GB:

    pip install -r requirements.txt

`patterns.py` needs `snapml`, whose Graph Feature Preprocessor is only available on Linux. `FCE_DATA` (default `data/`)
and `FCE_CACHE` (default `cache/`) set where the datasets and derived files live.

## Reproducing the experiments

1. Unpack the archives of the [data release](../../releases/tag/data-v1) into `cache/j45/`, or build them from the
   original files (`data/README.md`).
2. Run the tests: `python test_nets.py`, `python test_txgnn.py`, `python test_deep.py`, `python test_recent.py` and `python inference.py`, from
   `code/`.
3. Run `code/run_all.sh`, or single lines of it. For example, `python train.py main HI-Small --models gat --seeds 7`
   trains one model.

GPU message passing is not deterministic. A repeated run of an attention model with the same seed changes test PR-AUC by 0.03 to 0.05 on average on Elliptic and TabFormer (`results/runs/recheck`), so compare averages over seeds and not single runs. MLP runs repeat exactly.

## Licence

The code is released under the MIT licence. The prepared data keep the licences of their sources (`data/README.md`).
