# energy_analysis.py

import torch
from torch_geometric.data import Data
from typing import Tuple


def compute_dirichlet_energy(x: torch.Tensor, edge_index: torch.LongTensor, 
                           edge_weight: torch.Tensor = None) -> float:
    """
    Compute the unnormalized Dirichlet energy as defined in the paper:
    E_W(X) = 1/2 * sum_{(i,j) in E} w_ij * ||x_i - x_j||^2
    
    Args:
        x: Node features
        edge_index: Edge indices
        edge_weight: Edge weights (default to 1 if None)
    
    Returns:
        Dirichlet energy value
    """
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
    
    # Get features of source and target nodes
    x_i = x[edge_index[0]]
    x_j = x[edge_index[1]]
    
    # Compute squared distances
    diff = x_i - x_j
    squared_dist = (diff * diff).sum(dim=1)
    
    # Weighted sum
    energy = 0.5 * (edge_weight * squared_dist).sum()
    
    return energy.item()


def compute_normalized_energy(x: torch.Tensor, edge_index: torch.LongTensor,
                            edge_weight: torch.Tensor = None) -> float:
    """
    Compute the symmetric normalized Dirichlet energy:
    E^sym_W(X) = 1/2 * sum_{(i,j)} w_ij * ||x_i/sqrt(d_i) - x_j/sqrt(d_j)||^2
    """
    from torch_geometric.utils import degree
    
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
    
    # Compute degrees
    deg = degree(edge_index[0], num_nodes=x.size(0), dtype=x.dtype)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    
    # Normalize features
    x_norm = x * deg_inv_sqrt.view(-1, 1)
    
    # Compute energy with normalized features
    return compute_dirichlet_energy(x_norm, edge_index, edge_weight)


def compute_local_heterophily_correlation(x: torch.Tensor, edge_index: torch.LongTensor,
                                        edge_weight: torch.Tensor, polarity: torch.Tensor) -> float:
    """
    Compute the local heterophily correlation H(X; W, Φ) from the paper:
    H = sum_{(i,j) in E} w_ij * phi_ij * ||x_i - x_j||^2
    """
    # Get features of source and target nodes
    x_i = x[edge_index[0]]
    x_j = x[edge_index[1]]
    
    # Compute squared distances
    diff = x_i - x_j
    squared_dist = (diff * diff).sum(dim=1)
    
    # Compute correlation
    correlation = (edge_weight * polarity * squared_dist).sum()
    
    return correlation.item()


def analyze_leper_effect(data: Data, data_leper: Data) -> dict:
    """
    Analyze the effect of LePER on graph energy.
    
    Returns:
        Dictionary with energy metrics before and after LePER
    """
    x = data.x
    edge_index = data.edge_index
    
    # Original energy
    energy_before = compute_dirichlet_energy(x, edge_index)
    energy_norm_before = compute_normalized_energy(x, edge_index)
    
    # Energy after LePER
    edge_weight = data_leper.edge_weight
    energy_after = compute_dirichlet_energy(x, edge_index, edge_weight)
    energy_norm_after = compute_normalized_energy(x, edge_index, edge_weight)
    
    # Compute polarity for correlation analysis
    # edge_weight = 1 + lambda * polarity, so polarity = (edge_weight - 1) / lambda
    # Assuming lambda is embedded in the edge weights
    polarity = edge_weight - 1.0
    
    # Local heterophily correlation
    lhc = compute_local_heterophily_correlation(x, edge_index, 
                                               torch.ones_like(edge_weight), polarity)
    
    results = {
        'energy_before': energy_before,
        'energy_after': energy_after,
        'energy_reduction': energy_before - energy_after,
        'energy_reduction_pct': (energy_before - energy_after) / energy_before * 100,
        'energy_norm_before': energy_norm_before,
        'energy_norm_after': energy_norm_after,
        'local_heterophily_correlation': lhc,
        'mean_edge_weight': edge_weight.mean().item(),
        'std_edge_weight': edge_weight.std().item(),
        'min_edge_weight': edge_weight.min().item(),
        'max_edge_weight': edge_weight.max().item(),
    }
    
    return results 