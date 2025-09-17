# model/gcn.py

import torch
import torch.nn.functional as F
from torch.nn import Module, Dropout, Linear
from torch_geometric.nn import GCNConv


class GCN(Module):
    """
    A standard two-layer GCN model as described in the paper.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = Dropout(p=dropout)

    def forward(self, x, edge_index, edge_weight=None):
        # Layer 1
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = self.dropout(x)

        # Layer 2
        x = self.conv2(x, edge_index, edge_weight)

        return x