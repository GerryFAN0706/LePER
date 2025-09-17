# model/gat.py

import torch
import torch.nn.functional as F
from torch.nn import Module, Dropout
from torch_geometric.nn import GATConv


class GATWithLePER(Module):
    """
    GAT model with LePER logit bias support as described in the paper.
    """
    
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, 
                 heads: int = 8, dropout: float = 0.5, att_dropout: float = 0.5):
        super().__init__()
        
        # Layer 1: 8 attention heads, each producing hidden_channels/8 features
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads, 
                           dropout=att_dropout, add_self_loops=True)
        
        # Layer 2: 1 attention head for final prediction
        self.conv2 = GATConv(hidden_channels, out_channels, heads=1, 
                           dropout=att_dropout, add_self_loops=True)
        
        self.dropout = Dropout(p=dropout)
        
    def forward(self, x, edge_index, edge_weight=None, beta=0.0):
        """
        Forward pass with optional LePER logit bias.
        
        Args:
            x: Node features
            edge_index: Edge indices
            edge_weight: Edge weights from LePER (used to compute logit bias)
            beta: Strength of logit bias (0 means no bias)
        """
        # Compute polarity from edge weights if available
        edge_attr = None
        if edge_weight is not None and beta > 0:
            # Convert edge weights back to polarities
            # edge_weight = 1 + lambda * polarity, so polarity = (edge_weight - 1) / lambda
            # For simplicity, we use edge_weight - 1 as a proxy for polarity
            polarity = (edge_weight - 1.0).clamp(-1, 1)
            edge_attr = beta * polarity
        
        # Layer 1
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = F.elu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        
        return x 