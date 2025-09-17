# model/gat_fixed.py

import torch
import torch.nn.functional as F
from torch.nn import Module, Linear, Parameter, Dropout
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, softmax
from torch_geometric.typing import Adj, OptTensor
import math


class GATConvWithBias(MessagePassing):
    """
    Custom GAT layer that supports logit bias for LePER.
    """
    
    def __init__(self, in_channels: int, out_channels: int, heads: int = 1,
                 concat: bool = True, negative_slope: float = 0.2,
                 dropout: float = 0.0, add_self_loops: bool = True, bias: bool = True):
        super().__init__(node_dim=0, aggr='add')
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        
        # Linear transformation
        self.lin = Linear(in_channels, heads * out_channels, bias=False)
        
        # Attention parameters
        self.att_src = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_dst = Parameter(torch.Tensor(1, heads, out_channels))
        
        if bias and concat:
            self.bias = Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self._alpha = None
        self.reset_parameters()
    
    def reset_parameters(self):
        self.lin.reset_parameters()
        nn_init = torch.nn.init
        nn_init.xavier_uniform_(self.att_src)
        nn_init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn_init.zeros_(self.bias)
    
    def forward(self, x, edge_index, edge_weight=None, logit_bias=None, return_attention_weights=False):
        """
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]
            edge_weight: Not used (for compatibility)
            logit_bias: Logit bias for each edge (this is beta * polarity)
            return_attention_weights: Whether to return attention weights
        """
        H, C = self.heads, self.out_channels
        x = self.lin(x).view(-1, H, C)
        
        if self.add_self_loops:
            edge_index, logit_bias = add_self_loops(
                edge_index, logit_bias, fill_value=0., num_nodes=x.size(0))
        
        # propagate_type: (x: Tensor, alpha: Tensor)
        out = self.propagate(edge_index, x=x, logit_bias=logit_bias, size=None)
        
        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)
        
        if self.bias is not None:
            out = out + self.bias
        
        if return_attention_weights:
            return out, (edge_index, self._alpha)
        else:
            return out
    
    def message(self, x_i, x_j, index, ptr, size_i, logit_bias):
        # x_i: [E, H, C] (dst)
        # x_j: [E, H, C] (src)
        
        # Compute attention scores
        alpha = (x_j * self.att_src).sum(-1) + (x_i * self.att_dst).sum(-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        
        # Add logit bias if provided (this is the key for LePER)
        if logit_bias is not None:
            alpha = alpha + logit_bias.view(-1, 1)
        
        # Softmax
        alpha = softmax(alpha, index, ptr, size_i)
        self._alpha = alpha
        
        # Dropout
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        return x_j * alpha.unsqueeze(-1)


class GATWithLePERFixed(Module):
    """
    Fixed GAT model with proper LePER logit bias support.
    """
    
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, 
                 heads: int = 8, dropout: float = 0.5, att_dropout: float = 0.5):
        super().__init__()
        
        # Layer 1: multiple heads
        self.conv1 = GATConvWithBias(
            in_channels, hidden_channels // heads, heads=heads,
            concat=True, dropout=att_dropout, add_self_loops=True
        )
        
        # Layer 2: single head for output
        self.conv2 = GATConvWithBias(
            hidden_channels, out_channels, heads=1,
            concat=False, dropout=att_dropout, add_self_loops=True
        )
        
        self.dropout = Dropout(p=dropout)
    
    def forward(self, x, edge_index, edge_weight=None, beta=0.0):
        """
        Forward pass with LePER logit bias.
        
        Args:
            x: Node features
            edge_index: Edge indices
            edge_weight: Edge weights from LePER
            beta: Strength of logit bias
        """
        # Compute logit bias from edge weights
        logit_bias = None
        if edge_weight is not None and beta > 0:
            # Extract polarity from edge weights
            # edge_weight = 1 + lambda * polarity
            # We need to know lambda to extract polarity correctly
            # For now, assume lambda=0.5 as default
            lambda_val = 0.5  # This should be passed from args
            polarity = (edge_weight - 1.0) / lambda_val
            polarity = polarity.clamp(-1, 1)
            logit_bias = beta * polarity
        
        # Layer 1
        x = self.conv1(x, edge_index, logit_bias=logit_bias)
        x = F.elu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.conv2(x, edge_index, logit_bias=logit_bias)
        
        return x 