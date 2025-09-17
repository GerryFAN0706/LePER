# model/graphsage.py

import torch
import torch.nn.functional as F
from torch.nn import Module, Dropout
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree


class WeightedSAGEConv(MessagePassing):
    """
    A weighted version of SAGEConv that supports edge weights.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='add')  # "add" aggregation
        self.lin_src = torch.nn.Linear(in_channels, out_channels, bias=False)
        self.lin_dst = torch.nn.Linear(in_channels, out_channels, bias=True)
        
    def forward(self, x, edge_index, edge_weight=None):
        # Add self-loops
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, 
                                                fill_value=1.0, num_nodes=x.size(0))
        
        # Linearly transform node features
        x_src = self.lin_src(x)
        x_dst = self.lin_dst(x)
        
        # Propagate with edge weights
        out = self.propagate(edge_index, x=x_src, edge_weight=edge_weight)
        
        # Combine with self features
        return x_dst + out
    
    def message(self, x_j, edge_weight):
        # Apply edge weights during message passing
        return x_j * edge_weight.view(-1, 1) if edge_weight is not None else x_j
    
    def update(self, aggr_out):
        return aggr_out


class GraphSAGE(Module):
    """
    A two-layer GraphSAGE model with weighted mean aggregator.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float):
        super().__init__()

        # Use our weighted SAGE convolution
        self.conv1 = WeightedSAGEConv(in_channels, hidden_channels)
        self.conv2 = WeightedSAGEConv(hidden_channels, out_channels)

        self.dropout = Dropout(p=dropout)

    def forward(self, x, edge_index, edge_weight=None):
        # Layer 1
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = self.dropout(x)

        # Layer 2
        x = self.conv2(x, edge_index, edge_weight)

        return x