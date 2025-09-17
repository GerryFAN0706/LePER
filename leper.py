# leper.py

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_scatter import scatter_mean
from torch_geometric.utils import degree


def apply_leper(data: Data, lambda_val: float) -> Data:
    """
    Applies the LePER preprocessing to the graph data object.
    This function implements the logic from Section 2.1 and 2.2 of the paper.

    Args:
        data (Data): The input graph data object from PyTorch Geometric.
        lambda_val (float): The lambda hyperparameter for reweighting, λ ∈ [0, 1].

    Returns:
        Data: A new data object with edge_weight attribute modified by LePER.
    """
    x, edge_index = data.x, data.edge_index
    num_nodes = x.size(0)

    # 论文中提到 "standardize features per dataset", data_loader中已经做了
    # x = (x - x.mean(0)) / x.std(0)

    # 1. 计算邻居均值特征 x_bar_N(i)
    # 使用torch_scatter进行高效的邻居聚合
    # edge_index[1] 是边的源节点, edge_index[0] 是目标节点
    # 我们聚合源节点的特征到目标节点上
    neighbor_features = x[edge_index[1]]
    neighbor_mean = scatter_mean(neighbor_features, edge_index[0], dim=0, dim_size=num_nodes)

    # 处理孤立节点 (di=0)，论文定义 x_bar_N(i) = xi
    node_degrees = degree(edge_index[0], num_nodes=num_nodes)
    isolated_nodes_mask = (node_degrees == 0)
    neighbor_mean[isolated_nodes_mask] = x[isolated_nodes_mask]

    # 2. 计算局部中心化的、单位归一化的偏离向量 x_tilde_i
    deviation = x - neighbor_mean
    deviation = F.normalize(deviation, p=2, dim=1, eps=1e-8)  # 加eps防止除以0

    # 3. 定义边的极性 phi_ij = <x_tilde_i, x_tilde_j>
    dev_i = deviation[edge_index[0]]  # 边目标节点的偏离向量
    dev_j = deviation[edge_index[1]]  # 边源节点的偏离向量

    # 逐元素相乘再求和，即点积
    polarity = (dev_i * dev_j).sum(dim=-1)

    # 4. 边重加权 w'_ij = w_ij * (1 + λ * phi_ij)
    # 原始图是无权图, 所以 w_ij = 1
    new_edge_weight = 1.0 + lambda_val * polarity

    # 论文脚注提到 "applying max{0, ·} is a harmless safeguard"
    new_edge_weight = new_edge_weight.clamp(min=0)

    # 创建一个新的data对象以避免修改原始数据
    processed_data = data.clone()
    processed_data.edge_weight = new_edge_weight

    return processed_data