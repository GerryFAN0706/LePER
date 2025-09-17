# model/gat_simple.py

import torch
import torch.nn.functional as F
from torch.nn import Module, Dropout
from torch_geometric.nn import GATConv


class SimpleGAT(Module):
    """
    Simplified GAT that works better with heterophilous graphs.
    Since standard GAT doesn't support edge weights well, we use a simpler approach.
    """
    
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, 
                 heads: int = 4, dropout: float = 0.5, att_dropout: float = 0.2):
        super().__init__()
        
        # Use fewer heads for stability
        self.heads = heads
        
        # Layer 1: fewer heads for heterophilous graphs
        self.conv1 = GATConv(
            in_channels, 
            hidden_channels // heads, 
            heads=heads,
            dropout=att_dropout,
            add_self_loops=True,
            negative_slope=0.2
        )
        
        # Layer 2: single head
        self.conv2 = GATConv(
            hidden_channels, 
            out_channels, 
            heads=1,
            concat=False,
            dropout=att_dropout,
            add_self_loops=True,
            negative_slope=0.2
        )
        
        self.dropout = Dropout(p=dropout)
    
    def forward(self, x, edge_index, edge_weight=None, beta=0.0):
        """
        Forward pass.
        Note: This version doesn't use edge_weight directly since standard GAT doesn't support it well.
        For LePER + GAT, consider using GCN or GraphSAGE instead.
        """
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.conv2(x, edge_index)
        
        return x 