# main.py

import torch
import numpy as np
import argparse
import random
import os

from data.data_loader import get_dataset
from leper import apply_leper
from model.gcn import GCN
from model.graphsage import GraphSAGE
from engine import evaluate
from torch_geometric.loader import NeighborLoader


def set_seed(seed: int):
    """Sets the random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_experiment(args: argparse.Namespace):
    """
    Runs a single experiment configuration over 10 random seeds/splits.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    full_data, num_features, num_classes = get_dataset(name=args.dataset)

    test_accuracies = []

    print("-" * 50)
    print(f"Running on dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print(f"Using LePER: {args.use_leper}")
    if args.use_leper:
        print(f"Lambda for LePER: {args.lambda_val}")
    print(f"Batch Size: {args.batch_size if args.batch_size > 0 else 'Full-Batch'}")
    print("-" * 50)

    for split_idx in range(10):
        # [修改] 不再在这里设置种子，因为种子在脚本开始时已经全局设置
        # set_seed(split_idx)

        current_data = full_data.clone()
        current_data.train_mask = full_data.train_mask[:, split_idx]
        current_data.val_mask = full_data.val_mask[:, split_idx]
        current_data.test_mask = full_data.test_mask[:, split_idx]

        if args.use_leper:
            current_data = apply_leper(current_data, lambda_val=args.lambda_val)

        current_data = current_data.to(device)

        # 每次split都重新初始化模型，以确保随机性（如果种子未设置）
        # --- [修改2] 根据 args.model 选择模型 ---
        model_name = args.model.lower()
        if model_name == 'gcn':
            model = GCN(
                in_channels=num_features, hidden_channels=args.hidden_dim,
                out_channels=num_classes, dropout=args.dropout
            ).to(device)
        elif model_name == 'graphsage':
            model = GraphSAGE(
                in_channels=num_features, hidden_channels=args.hidden_dim,
                out_channels=num_classes, dropout=args.dropout
            ).to(device)
        else:
            raise ValueError(f"Model '{args.model}' not supported.")
        # --- 修改结束 ---

        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        criterion = torch.nn.CrossEntropyLoss()

        if args.batch_size > 0:
            train_loader = NeighborLoader(
                data=current_data, num_neighbors=[15, 10],
                batch_size=args.batch_size, input_nodes=current_data.train_mask,
                shuffle=True
            )
        else:
            train_loader = [current_data]

        best_val_acc = 0
        best_test_acc = 0
        patience_counter = 0
        stop_epoch = args.epochs

        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index, getattr(batch, 'edge_weight', None))

                if hasattr(batch, 'batch_size'):
                    loss = criterion(out[:batch.batch_size], batch.y[:batch.batch_size])
                else:
                    loss = criterion(out[batch.train_mask], batch.y[batch.train_mask])

                loss.backward()
                optimizer.step()

            val_acc, test_acc = evaluate(model, current_data)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                stop_epoch = epoch
                break

        early_stop_info = f"(Early stopping at epoch {stop_epoch})" if stop_epoch < args.epochs else ""
        print(f"Split {split_idx:02d} | Best Test Accuracy: {best_test_acc:.4f} {early_stop_info}")
        test_accuracies.append(best_test_acc)

    mean_acc = np.mean(test_accuracies)
    std_acc = np.std(test_accuracies)

    print("\n" + "=" * 50)
    print("Final Summary:")
    print(f"Dataset: {args.dataset} | LePER: {args.use_leper}")
    print(f"Mean Test Accuracy: {mean_acc * 100:.2f}%")
    print(f"Standard Deviation: {std_acc * 100:.2f}%")
    print("=" * 50 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LePER Main Experiment with Mini-Batching')

    # [新增] 灵活的种子设置
    parser.add_argument('--seed', type=int, default=22, help='Random seed for reproducibility. If None, run is random.')

    parser.add_argument(
        '--dataset', type=str, default='Wisconsin',
        help='Dataset to use. Options: Texas, Wisconsin, Cornell, Chameleon, Squirrel, Actor'
    )
    parser.add_argument(
        '--batch_size', type=int, default=0,
        help='Batch size for training. Use 0 or a negative number for full-batch training.'
    )

    parser.add_argument('--model', type=str, default='GCN', help=' GCN, GraphSAGE')
    parser.add_argument('--hidden_dim', type=int, default=64, help='Hidden dimension size')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate for GCN')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--epochs', type=int, default=1000, help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=100, help='Patience for early stopping')

    optimal_lambdas = {
        'texas': 0.5, 'wisconsin': 0.5, 'cornell': 0.5,
        'chameleon': 0.5, 'squirrel': 0.5, 'actor': 0.5
    }

    args = parser.parse_args()

    # [修改] 在脚本开始时根据参数设置种子
    if args.seed is not None:
        print(f"Setting global seed to {args.seed} for reproducibility.")
        set_seed(args.seed)

    print(f"\n{'#' * 60}")
    print(f"###### Starting Experiments for Dataset: {args.dataset.upper()} ######")
    print(f"{'#' * 60}")

    print("\n--- Running GCN Baseline ---")
    base_args = argparse.Namespace(**vars(args))
    base_args.use_leper = False
    run_experiment(base_args)

    print("\n--- Running GCN + LePER ---")
    leper_args = argparse.Namespace(**vars(args))
    leper_args.use_leper = True
    leper_args.lambda_val = optimal_lambdas.get(args.dataset.lower(), 0.5)
    run_experiment(leper_args)