# PB-BO

Official implementation of **Parameter-Centric and Bottleneck-Aware Bayesian Optimization for Microarchitecture Exploration**, accepted for publication in **IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD)**.

PB-BO is a parameter-centric and bottleneck-aware Bayesian optimization framework for microarchitecture exploration. This repository provides the Python implementation, pretrained PPA surrogate, offline BOOM dataset, and a complete search demo.

## Overview

PB-BO improves microarchitecture design space exploration from two complementary directions: **parameter-centric representation** and **bottleneck-aware search**.

<p align="center">
  <a href="figures/intro.pdf">
    <img src="figures/intro.png" width="760" alt="Challenges in existing microarchitecture exploration">
  </a>
</p>

<p align="center">
  <b>Fig. 1.</b> Challenges in Existing Microarchitecture Exploration.
</p>

PB-BO replaces value-centric design encoding with parameter-centric encoding that associates architectural parameters with their RTL/AST context, combining text, structure, and hierarchy features for PPA prediction and uncertainty estimation.

<p align="center">
  <a href="figures/overview.pdf">
    <img src="figures/overview.png" width="650" alt="Overview of the PB-BO framework">
  </a>
</p>

<p align="center">
  <b>Fig. 2.</b> Overview of the PB-BO Framework.
</p>

In the closed-loop exploration flow, PB-BO pairs expected hypervolume improvement (EHVI) with bottleneck-aware LLM re-ranking grounded in measured hardware counters and exploration memory.

## Repository

- `pbbo/`: core PB-BO CLI, PPA surrogate, EHVI search, and bottleneck-aware re-ranking (`pbbo/bottleneck/`).
- `dataset/offline.csv`: 4,997 BOOM configurations with 26 parameters, nine benchmark IPCs, power, area, and runtime.
- `data/bert/`: trained 128-dimensional BERT adapter and parameter descriptions.
- `data/offline_bo/`: precomputed text, AST, and hierarchy features with measured PPA targets.
- `data/raw/offlineset/structured_stats.json`: measured hardware counters for bottleneck-aware re-ranking.
- `data/checkpoints/pretrained/model.pt`: pretrained PPA surrogate checkpoint.
- `scripts/` & `configs/`: offline feature pack builder and BERT adapter training scripts.
- `outputs/demo/search.json`: recorded 17-round offline search demo (seed 42, Qwen3.8-27B, HV = 0.8995, ADRS = 0.4647).
- `tests/`: unit tests for the surrogate, feature pack, and re-ranker.

## Quick Start

Requires Python 3.10+ (CUDA is detected automatically; pass `--device cpu` for CPU).

```bash
# Install dependencies and run unit tests
pip install -r requirements-data.txt
python -m unittest discover -s tests -v

# Evaluate the pretrained surrogate on unseen designs
python -m pbbo evaluate --device cpu --unseen-designs-only

# Run a 1-round CPU smoke check (EHVI only, no LLM required)
python -m pbbo search --device cpu --seed 42 --budget 1 --gp-steps 1 --candidate-pool-size 12

# Run full PB-BO search with LLM re-ranking (configure .env from .env.example, or pass --llm-config)
python -m pbbo --llm --seed 42
```

To build a custom feature pack and train the surrogate from your own labeled designs (see [configs/build_workspace.example.json](configs/build_workspace.example.json) and [data/bert/README.md](data/bert/README.md)):

```bash
python -m scripts.build_offline_bo --config /path/to/config.json --output-dir runs/training_data
python -m pbbo train --data runs/training_data/embedding
```


## Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@article{sun2026pbbo,
  title   = {Parameter-Centric and Bottleneck-Aware Bayesian Optimization for Microarchitecture Exploration},
  author  = {Xin Sun and Tianyang Zhang and Donger Luo and
             Xinyun Zhang and Hao Geng and Qing He and Yuyang Ye},
  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},
  year    = {to be published}
}
```