# model/appnp_improved.py

import torch
import torch.nn.functional as F
from torch.nn import Module, Linear, Dropout, BatchNorm1d
from torch_geometric.nn import APPNP as APPNPConv


class ImprovedAPPNP(Module):
    """
    Improved APPNP model optimized for heterophilous graphs.
    Key changes:
    - Adjustable K and alpha for different datasets
    - Batch normalization for stability
    - Better initialization
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 K: int = 10, alpha: float = 0.2, dropout: float = 0.5,
                 use_bn: bool = True):
        super().__init__()

        # Feature transformation layers
        self.lin1 = Linear(in_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, out_channels)

        # Batch normalization
        self.use_bn = use_bn
        if use_bn:
            self.bn1 = BatchNorm1d(hidden_channels)

        # APPNP propagation layer
        # For heterophilous graphs, larger alpha (less propagation) is often better
        self.prop = APPNPConv(K=K, alpha=alpha, add_self_loops=True,
                             normalize='symmetric', cached=True)

        self.dropout = Dropout(p=dropout)

        # Better initialization
        self.reset_parameters()

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        if self.use_bn:
            self.bn1.reset_parameters()

    def forward(self, x, edge_index, edge_weight=None):
        """
        Forward pass with APPNP propagation.
        """
        # Feature transformation
        x = self.dropout(x)
        x = self.lin1(x)

        if self.use_bn:
            x = self.bn1(x)

        x = F.relu(x)
        x = self.dropout(x)
        x = self.lin2(x)

        # Propagation with edge weights
        x = self.prop(x, edge_index, edge_weight=edge_weight)

        return x


class APPNPHeterophily(Module):
    """
    The APPNP model from the "Predict then Propagate" paper.

    This implementation follows the standard structure:
    1. A two-layer MLP for feature transformation.
    2. An APPNPConv layer for propagating these transformed features.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 K: int, alpha: float, dropout: float):
        """
        Args:
            in_channels (int): Dimensionality of input features.
            hidden_channels (int): Dimensionality of the hidden layer.
            out_channels (int): Dimensionality of output features (num_classes).
            K (int): Number of propagation steps.
            alpha (float): Teleport probability (1 - alpha is the restart probability).
            dropout (float): Dropout rate.
        """
        super().__init__()

        # Feature transformation layers
        self.lin1 = Linear(in_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, out_channels)

        # Propagation layer
        self.prop = APPNPConv(K=K, alpha=alpha, add_self_loops=True)

        self.dropout = Dropout(p=dropout)

    def forward(self, x, edge_index, edge_weight=None):
        # 1. Feature Transformation (MLP part)
        # This computes the initial "predictions" or logits.
        x = F.relu(self.lin1(x))
        x = self.dropout(x)
        x = self.lin2(x)

        # 2. Propagation Part
        # The APPNPConv layer propagates the initial predictions.
        # It seamlessly uses edge_weight if provided, which is perfect for LePER.
        x = self.prop(x, edge_index, edge_weight=edge_weight)

        return x