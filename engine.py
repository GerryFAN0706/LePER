# engine.py

import torch
from torch.nn import Module
from torch.optim import Optimizer
from torch_geometric.data import Data


def train_one_epoch(model: Module, data: Data, optimizer: Optimizer, criterion):
    model.train()
    optimizer.zero_grad()

    # 安全地获取edge_weight，如果不存在则为None
    edge_weight = getattr(data, 'edge_weight', None)

    out = model(data.x, data.edge_index, edge_weight)

    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model: Module, data: Data):
    model.eval()

    edge_weight = getattr(data, 'edge_weight', None)

    out = model(data.x, data.edge_index, edge_weight)
    pred = out.argmax(dim=1)

    # 计算验证集和测试集准确率
    val_correct = (pred[data.val_mask] == data.y[data.val_mask]).sum()
    val_acc = int(val_correct) / int(data.val_mask.sum())

    test_correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
    test_acc = int(test_correct) / int(data.test_mask.sum())

    return val_acc, test_acc