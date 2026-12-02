# PB-BO

PB-BO is a parameter-centric and bottleneck-aware Bayesian optimization framework for microarchitecture exploration. The repository includes the Python implementation, a pretrained PPA surrogate, the public BOOM dataset, and a complete offline demo.

## Overview

PB-BO improves microarchitecture design space exploration through **parameter-centric representation** and **bottleneck-aware search**.

<p align="center">
  <a href="figures/intro.pdf">
    <img src="figures/intro.png" width="760" alt="Challenges in existing microarchitecture exploration">
  </a>
</p>

<p align="center">
  <b>Fig. 1. Challenges in Existing Microarchitecture Exploration.</b>
</p>

PB-BO associates architectural parameters with their RTL/AST context and combines text, structure, and hierarchy features to predict performance, power, and area (PPA). The surrogate predicts PPA means with a neural network and estimates uncertainty with one Gaussian process per objective.

<p align="center">
  <a href="figures/overview.pdf">
    <img src="figures/overview.png" width="650" alt="Overview of the PB-BO framework">
  </a>
</p>

<p align="center">
  <b>Fig. 2. Overview of the PB-BO Framework.</b>
</p>

Expected hypervolume improvement (EHVI) ranks the remaining candidates. By default, PB-BO updates the surrogate's MLP prediction heads using the training reference features and newly evaluated designs, then refits the per-objective GPs (`--surrogate-update heads`). Use `--surrogate-update gp-only` to freeze the MLP mean predictor and refit the GPs.

With language-model reranking enabled, PB-BO shortlists 12 designs by EHVI and can prune candidates using exploration memory and predicted dominance. For each retained candidate, it pairs parameter changes with counter rates per 1,000 cycles from the nearest evaluated design and compares those rates within the same benchmark and counter. The reranker also sees measured history, Pareto points, and joint batch forecasts that use GP covariance across candidate designs. History retrieval uses β = 0.6. The final score combines 0.2 × max-scaled EHVI and 0.8 × the language-model score. If reranking fails validation after a retry, the round uses the EHVI order.

Offline evaluation reveals stored PPA measurements for up to three selected designs per round by default. Search uses `--reference 0.7 625.0 2500000.0` by default for EHVI, in units of IPC, mW, and µm². Reported metrics use z-score normalization over the offline pool. Reported HV uses the paper's `1.1M` reference, where each coordinate of `M` is the maximum absolute normalized value for that objective in the pool.

## Repository

- `pbbo/` contains the Python CLI, PPA surrogate, and offline search. `pbbo/bottleneck/` contains hardware-counter evidence, exploration memory, and LLM reranking.
- `dataset/offline.csv` contains 4,997 BOOM configurations with 26 parameters, nine benchmark IPC values, power, area, and runtime.
- `data/bert/` contains the trained 128-dimensional BERT adapter and parameter descriptions.
- `data/offline_bo/` contains ready-to-use text, AST, and hierarchy features, their configuration table, and measured PPA tensors.
- `data/raw/offlineset/structured_stats.json` contains the measured hardware counters for reranking.
- [`data/checkpoints/pretrained/model.pt`](data/checkpoints/pretrained/model.pt) is the refactored release checkpoint for the supplied feature pack and demo. It differs from the earlier checkpoint used for Tables IV and V in the paper.
- `scripts/` contains data preparation and BERT adapter training scripts. `configs/` contains their configuration files.
- `outputs/demo/search.json` contains the 17-round search record for seed 42.

## Environment

Use Python 3.10 or later. Run the commands from the repository root. PB-BO detects CUDA automatically and accepts `--device cpu`.

```bash
python -m pip install -r requirements-data.txt
python -m unittest discover -s tests -v
```

For LLM reranking, copy [.env.example](.env.example) to `.env`, fill in your endpoint URL and API key, and run `source .env`. Set the endpoint's model ID with `OPENAI_MODEL`.

Alternatively, save this example as `llm-api.yaml` and fill in your endpoint settings. The API key field below is a placeholder.

```yaml
active_provider: local
providers:
  local:
    model: qwen3.8-27b
    base_url: http://localhost:8000/v1
    api_key: "YOUR_API_KEY"
```

Run `python -m pbbo search --llm-config llm-api.yaml --seed 42`. Use `--llm-provider` to override `active_provider`.

## Offline search demo

The recorded demo uses Qwen3.8-27B, the bundled checkpoint, seed 42, and the default `--surrogate-update heads`. It achieves **HV = 0.8995** and **ADRS = 0.4647** on the 4,997-design offline pool. PB-BO starts with 10 designs and evaluates 50 more over 17 rounds. The first 16 rounds evaluate three designs each, and the final round evaluates two.

The JSON records the initial designs, each round's shortlist, predictions, re-ranking scores and reasons, and selections, followed by the final Pareto set and metrics. [Recorded demo](outputs/demo/search.json)

A fresh request can return different scores or selections.

```bash
python -m pbbo --llm --seed 42
```

Search is the default command. It starts with 10 designs, evaluates 50 more, and writes `runs/search.json`. Use `python -m pbbo search --help` to see the search options.

The one-round CPU check uses EHVI and needs no LLM endpoint.

```bash
python -m pbbo search --device cpu --seed 42 --budget 1 --gp-steps 1 --candidate-pool-size 12
```

## Held-out prediction

The refactored release checkpoint yields the following results on all 4,997 unseen designs.

| Metric | IPC | Power | Area |
| --- | ---: | ---: | ---: |
| MAPE | 4.95% | 4.35% | 5.49% |
| Spearman | 0.947 | 0.924 | 0.978 |

Use `--unseen-designs-only` to exclude designs used for supervised training, text–AST alignment, or checkpoint selection.

```bash
python -m pbbo evaluate --device cpu --unseen-designs-only
```

## Training

To train on your own labeled configurations, prepare a training feature pack with [the workspace configuration example](configs/build_workspace.example.json). See [BERT assets](data/bert/README.md) for the text encoder.

Upstream RTL generation, Verilator simulation, Synopsys Design Compiler synthesis, and PyVerilog AST extraction are external to this repository. The builder takes those measurements and extracted structures as inputs.

```bash
python -m scripts.build_offline_bo --config /path/to/training-config.json \
  --output-dir runs/training_data
python -m pbbo train --data runs/training_data/embedding
```

Prepare the training and candidate packs with the same text encoder, AST templates, and WL basis. To prepare a candidate pack from RTL, pass the training pack's `embedding/system_wl_embeddings.pt` to the builder with `--wl-basis`.

The offline feature pack is paired with the bundled checkpoint. The builder can reuse its cached text embeddings with `--reuse-bert data/offline_bo/embedding/bert_embeddings.pt` to preserve the text feature basis. Use trusted feature packs because the AST templates are serialized with Python pickle.

## Citation (BibTeX)

```bibtex
@unpublished{sun_pbbo,
  author = {Xin Sun and Tianyang Zhang and Donger Luo and Xinyun Zhang and Hao Geng and Qing He and Yuyang Ye},
  title = {{Parameter-Centric and Bottleneck-Aware Bayesian Optimization for Microarchitecture Exploration}},
  note = {Accepted for publication in IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems}
}
```
