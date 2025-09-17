# model/mlp.py

import torch.nn.functional as F
from torch.nn import Module, Dropout, Linear

class MLP(Module):
    """
    A standard two-layer Multi-Layer Perceptron (MLP) model.

    This model serves as a baseline in graph-based tasks to evaluate the
    performance contribution of node features alone, without any message passing
    or graph structural information.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float):
        """
        Args:
            in_channels (int): Dimensionality of input features.
            hidden_channels (int): Dimensionality of the hidden layer.
            out_channels (int): Dimensionality of output features (number of classes).
            dropout (float): Dropout rate.
        """
        super().__init__()

        # First linear layer
        self.lin1 = Linear(in_channels, hidden_channels)

        # Second linear layer
        self.lin2 = Linear(hidden_channels, out_channels)

        # Dropout layer
        self.dropout = Dropout(p=dropout)

    def forward(self, x, edge_index=None, edge_weight=None):
        """
        Forward pass for the MLP.

        Crucially, this method IGNORES the 'edge_index' and 'edge_weight'
        arguments to conform to the "no edges" baseline requirement.

        Args:
            x (Tensor): Node feature matrix.
            edge_index (Tensor, optional): Ignored. Included for API consistency.
            edge_weight (Tensor, optional): Ignored. Included for API consistency.

        Returns:
            Tensor: The final node logits.
        """
        # Layer 1
        x = self.lin1(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Layer 2
        x = self.lin2(x)

        return x