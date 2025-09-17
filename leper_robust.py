# leper_robust.py

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_scatter import scatter_mean, scatter
from torch_geometric.utils import degree


def huber_mean(values, indices, num_nodes, delta=1.0):
    """
    Compute Huber-robust mean for each node's neighbors.
    """
    # Simple approximation: clip extreme values before averaging
    clipped_values = torch.clamp(values, -delta, delta)
    return scatter_mean(clipped_values, indices, dim=0, dim_size=num_nodes)


def trimmed_mean(values, indices, num_nodes, trim_ratio=0.1):
    """
    Compute trimmed mean by removing top and bottom percentiles.
    """
    # Group values by target node
    result = torch.zeros(num_nodes, values.size(1), device=values.device)
    
    for node_id in range(num_nodes):
        mask = (indices == node_id)
        if mask.any():
            node_values = values[mask]
            if len(node_values) > 2:
                # Sort and trim
                sorted_vals, _ = torch.sort(node_values, dim=0)
                trim_count = max(1, int(len(node_values) * trim_ratio))
                trimmed = sorted_vals[trim_count:-trim_count]
                result[node_id] = trimmed.mean(dim=0) if len(trimmed) > 0 else node_values.mean(dim=0)
            else:
                result[node_id] = node_values.mean(dim=0)
    
    return result


def apply_leper_robust(data: Data, lambda_val: float, centering='mean', delta=1.0, trim_ratio=0.1):
    """
    Enhanced LePER with robust centering options.
    
    Args:
        data: PyG data object
        lambda_val: Lambda for reweighting
        centering: 'mean', 'huber', or 'trimmed'
        delta: Huber delta parameter
        trim_ratio: Trimming ratio for trimmed mean
    """
    x, edge_index = data.x, data.edge_index
    num_nodes = x.size(0)
    
    # Standardize features if not already done
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)
    
    # Compute neighbor statistics based on centering method
    neighbor_features = x[edge_index[1]]
    
    if centering == 'mean':
        neighbor_mean = scatter_mean(neighbor_features, edge_index[0], dim=0, dim_size=num_nodes)
    elif centering == 'huber':
        neighbor_mean = huber_mean(neighbor_features, edge_index[0], num_nodes, delta)
    elif centering == 'trimmed':
        neighbor_mean = trimmed_mean(neighbor_features, edge_index[0], num_nodes, trim_ratio)
    else:
        raise ValueError(f"Unknown centering method: {centering}")
    
    # Handle isolated nodes
    node_degrees = degree(edge_index[0], num_nodes=num_nodes)
    isolated_nodes_mask = (node_degrees == 0)
    neighbor_mean[isolated_nodes_mask] = x[isolated_nodes_mask]
    
    # Compute normalized deviations
    deviation = x - neighbor_mean
    # Add small regularization for numerical stability
    deviation = F.normalize(deviation, p=2, dim=1, eps=1e-6)
    
    # Compute edge polarities
    dev_i = deviation[edge_index[0]]
    dev_j = deviation[edge_index[1]]
    polarity = (dev_i * dev_j).sum(dim=-1)
    
    # Edge reweighting with additional options
    new_edge_weight = 1.0 + lambda_val * polarity
    new_edge_weight = new_edge_weight.clamp(min=0)
    
    # Create new data object
    processed_data = data.clone()
    processed_data.edge_weight = new_edge_weight
    
    return processed_data 