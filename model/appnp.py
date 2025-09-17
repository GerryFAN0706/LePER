# model/appnp.py

import torch
import torch.nn.functional as F
from torch.nn import Module, Linear, Dropout
from torch_geometric.nn import APPNP as APPNPConv


class APPNP(Module):
    """
    APPNP model with decoupled propagation that naturally supports edge weights.
    """
    
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, 
                 K: int = 10, alpha: float = 0.1, dropout: float = 0.5):
        super().__init__()
        
        # Feature transformation layers (no graph structure used here)
        self.lin1 = Linear(in_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, out_channels)
        
        # APPNP propagation layer
        self.prop = APPNPConv(K=K, alpha=alpha, add_self_loops=True)
        
        self.dropout = Dropout(p=dropout)
        
    def forward(self, x, edge_index, edge_weight=None):
        """
        Forward pass with APPNP propagation.
        
        The APPNP layer naturally supports edge weights, making it ideal for LePER.
        """
        # Feature transformation (no graph info)
        x = self.dropout(x)
        x = self.lin1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.lin2(x)
        
        # Propagation with personalized PageRank
        x = self.prop(x, edge_index, edge_weight=edge_weight)
        
        return x 