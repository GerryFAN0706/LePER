# LePER: Label-Free Edge Polarity Reweighting for Heterophily

This repository contains the implementation of **LePER** (Label-Free Edge Polarity Reweighting), a lightweight preprocessing method that improves Graph Neural Networks (GNNs) performance on heterophilous graphs.

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Code Structure](#code-structure)
- [Key Components](#key-components)
- [Running Experiments](#running-experiments)
- [Advanced Usage](#advanced-usage)
- [Expected Results](#expected-results)
- [Troubleshooting](#troubleshooting)

## Overview

LePER is a training-free, label-free graph preprocessing technique that:
- Computes local-context aware edge polarities
- Reweights graph edges based on context consistency
- Works as a plug-and-play module for any GNN architecture
- Particularly effective on heterophilous graphs where connected nodes have different labels

### Key Features
- **No Training Required**: One-pass preprocessing
- **Architecture Agnostic**: Works with GCN, GraphSAGE, GAT, APPNP, etc.
- **Theoretically Grounded**: Based on Dirichlet energy minimization
- **Efficient**: O(md) complexity where m is number of edges, d is feature dimension

## Installation

### Requirements
```bash
Python >= 3.8
PyTorch >= 1.12.0
PyTorch Geometric >= 2.0.0
numpy
torch-scatter
```

## Code Structure

```
LePER/
├── data/
│   └── data_loader.py          # Dataset loading utilities
├── model/
│   ├── gcn.py                  # GCN model
│   ├── graphsage.py            # GraphSAGE with edge weight support
│   ├── gat.py                  # GAT with LePER logit bias
│   └── appnp.py                # APPNP model
├── leper.py                    # Core LePER algorithm
├── leper_robust.py             # Robust centering variants
├── energy_analysis.py          # Dirichlet energy diagnostics
├── engine.py                   # Training/evaluation utilities
├── main.py                     # Basic experiment runner
├── main_enhanced.py            # Enhanced runner with all features
├── hyperparameter_search.py    # Automatic hyperparameter tuning
└── README.md                   # This file
```

## Key Components

### 1. Core LePER Algorithm (`leper.py`)

The main algorithm implements the following steps:
1. **Compute neighbor mean features** for each node
2. **Calculate locally centered deviations** from neighbor means
3. **Compute edge polarities** as cosine similarity between deviations
4. **Reweight edges** using formula: `w'_ij = w_ij(1 + λ*φ_ij)`

```python
from leper import apply_leper

# Basic usage
processed_data = apply_leper(data, lambda_val=0.5)
```

### 2. Robust Variants (`leper_robust.py`)

Enhanced version with robust centering options:
- **Huber mean**: Robust to outliers
- **Trimmed mean**: Removes extreme values

```python
from leper_robust import apply_leper_robust

# Use Huber centering
processed_data = apply_leper_robust(data, lambda_val=0.5, centering='huber', delta=1.0)

# Use trimmed mean
processed_data = apply_leper_robust(data, lambda_val=0.5, centering='trimmed', trim_ratio=0.1)
```

### 3. Model Implementations

#### GCN (`model/gcn.py`)
Standard 2-layer GCN that naturally supports edge weights.

#### GraphSAGE (`model/graphsage.py`)
Custom implementation with `WeightedSAGEConv` to properly use edge weights from LePER.

#### GAT (`model/gat.py`)
GAT with logit bias mechanism for incorporating LePER polarities:
```python
# GAT uses beta parameter for logit bias strength
model(x, edge_index, edge_weight, beta=0.5)
```

#### APPNP (`model/appnp.py`)
Decoupled propagation that naturally supports edge weights.

### 4. Energy Analysis (`energy_analysis.py`)

Tools for analyzing LePER's effect on graph energy:
```python
from energy_analysis import analyze_leper_effect

results = analyze_leper_effect(original_data, leper_data)
print(f"Energy reduction: {results['energy_reduction_pct']:.2f}%")
```

## Running Experiments

### Basic Usage

1. **Run baseline GCN on Wisconsin dataset:**
```bash
python main.py --dataset Wisconsin --model GCN
```

2. **Compare with and without LePER:**
```bash
# This automatically runs both baseline and LePER versions
python main.py --dataset Wisconsin --model GCN
```

### Enhanced Usage

The enhanced version provides more options and features:

1. **Run specific model with LePER:**
```bash
python main_enhanced.py --dataset Wisconsin --model GCN --use_leper
```

2. **Use robust centering:**
```bash
python main_enhanced.py --dataset Wisconsin --model GCN --use_leper --use_robust --centering huber
```

3. **Run GAT with logit bias:**
```bash
python main_enhanced.py --dataset Wisconsin --model GAT --use_leper --beta 0.5
```

4. **Enable energy analysis:**
```bash
python main_enhanced.py --dataset Wisconsin --model GCN --use_leper --analyze_energy
```

### Hyperparameter Search

Find optimal parameters automatically:

```bash
# Basic search
python hyperparameter_search.py --dataset Wisconsin --model GCN

# Include robust centering methods
python hyperparameter_search.py --dataset Wisconsin --model GCN --use_robust

# Search and run final evaluation
python hyperparameter_search.py --dataset Wisconsin --model GAT --run_final
```

### Batch Experiments

Run all experiments at once:

**Linux/Mac:**
```bash
chmod +x run_all_experiments.sh
./run_all_experiments.sh
```

**Windows:**
```powershell
# Run each command manually or create a PowerShell script
python main_enhanced.py --dataset Texas --model GCN --use_leper
python main_enhanced.py --dataset Texas --model GraphSAGE --use_leper
# ... continue for other datasets and models
```

## Advanced Usage

### Custom Hyperparameters

```bash
# Specify lambda value
python main_enhanced.py --dataset Wisconsin --model GCN --use_leper --lambda_val 0.75

# GAT with custom beta
python main_enhanced.py --dataset Wisconsin --model GAT --use_leper --beta 0.25

# Custom training parameters
python main_enhanced.py --dataset Wisconsin --model GCN --use_leper \
    --hidden_dim 128 --dropout 0.6 --lr 0.005 --epochs 2000
```

### Mini-batch Training

For large graphs, use mini-batch training:
```bash
python main_enhanced.py --dataset Squirrel --model GCN --use_leper --batch_size 512
```

### Different Random Seeds

Test robustness with different seeds:
```bash
for seed in 42 123 456 789; do
    python main_enhanced.py --dataset Wisconsin --model GCN --use_leper --seed $seed
done
```

