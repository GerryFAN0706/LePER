# data/data_loader.py

import torch
from torch_geometric.datasets import WebKB, WikipediaNetwork, Actor
import torch_geometric.transforms as T
from torch_geometric.utils import to_undirected


def get_dataset(name: str, root: str = 'datasets/'):
    """
    Loads the specified dataset from PyTorch Geometric.
    Supports all six heterophilous benchmark datasets from the paper.

    Args:
        name (str): The name of the dataset. Case-insensitive.
        root (str): The root directory to save the dataset.

    Returns:
        A tuple of (data, num_features, num_classes).
    """
    dataset_name_lower = name.lower()

    if dataset_name_lower in ['texas', 'wisconsin', 'cornell']:
        dataset = WebKB(root=root, name=name, transform=T.NormalizeFeatures())
    elif dataset_name_lower in ['chameleon', 'squirrel']:
        dataset = WikipediaNetwork(root=root, name=name, transform=T.NormalizeFeatures())
    elif dataset_name_lower == 'actor':
        dataset = Actor(root=root, transform=T.NormalizeFeatures())
    else:
        raise ValueError(f"Dataset '{name}' not supported.")

    data = dataset[0]

    # 确保图是无向的，以匹配论文中无向图的设定
    # 对于某些数据集，这步可能是冗余的，但能确保一致性
    if not data.is_undirected():
        data.edge_index = to_undirected(data.edge_index)

    # 幸运的是，PyG为所有这六个数据集都提供了10个固定的划分
    # 所以我们的主逻辑无需更改

    return data, dataset.num_features, dataset.num_classes