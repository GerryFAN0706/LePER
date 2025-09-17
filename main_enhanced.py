# main_enhanced.py

import torch
import numpy as np
import argparse
import random
import os
from collections import defaultdict

from data.data_loader import get_dataset
from leper import apply_leper
from leper_robust import apply_leper_robust
from model.gcn import GCN
from model.graphsage import GraphSAGE
from model.gat import GATWithLePER
from model.gat_simple import SimpleGAT
from model.gat_fixed import GATWithLePERFixed
from model.appnp import APPNP
from model.appnp_improved import ImprovedAPPNP, APPNPHeterophily
from engine import evaluate
from energy_analysis import analyze_leper_effect
from torch_geometric.loader import NeighborLoader
from model.mlp import MLP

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


def create_model(model_name: str, num_features: int, hidden_dim: int, 
                 num_classes: int, dropout: float, device, dataset_name: str = None):
    """Create model based on name with dataset-specific configurations."""
    model_name = model_name.lower()
    
    if model_name == 'gcn':
        model = GCN(
            in_channels=num_features, hidden_channels=hidden_dim,
            out_channels=num_classes, dropout=dropout
        )
    elif model_name == 'mlp':  # <-- 添加这个分支
        model = MLP(
            in_channels=num_features, hidden_channels=hidden_dim,
            out_channels=num_classes, dropout=dropout
    )
    elif model_name == 'graphsage':
        model = GraphSAGE(
            in_channels=num_features, hidden_channels=hidden_dim,
            out_channels=num_classes, dropout=dropout
        )
    elif model_name == 'gat':
        # Use simple GAT for heterophilous graphs
        model = GATWithLePERFixed(
            in_channels=num_features, hidden_channels=hidden_dim,
            out_channels=num_classes, heads=4, dropout=dropout, att_dropout=0.2
        )
    elif model_name == 'appnp':
        # Use dataset-specific APPNP configuration
        if dataset_name and dataset_name.lower() in ['wisconsin', 'texas', 'cornell', 'actor']:
            # For highly heterophilous datasets, use less propagation
            model = ImprovedAPPNP(
                in_channels=num_features, hidden_channels=hidden_dim,
                out_channels=num_classes, dropout=dropout
            )
        else:
            # For other datasets, use improved APPNP with adaptive parameters
            model = ImprovedAPPNP(
                in_channels=num_features, hidden_channels=hidden_dim,
                out_channels=num_classes, K=10, alpha=0.2, dropout=dropout
            )
    else:
        raise ValueError(f"Model '{model_name}' not supported.")
    
    return model.to(device)


def run_experiment_enhanced(args: argparse.Namespace):
    """
    Enhanced experiment with all improvements.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    full_data, num_features, num_classes = get_dataset(name=args.dataset)
    
    test_accuracies = []
    energy_stats = defaultdict(list)
    
    print("-" * 70)
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print(f"Using LePER: {args.use_leper}")
    if args.use_leper:
        print(f"Lambda: {args.lambda_val}, Centering: {args.centering}")
        if args.model.lower() == 'gat':
            print(f"GAT Note: Standard GAT doesn't use edge weights effectively")
    print("-" * 70)
    
    for split_idx in range(args.num_runs):
        current_data = full_data.clone()
        current_data.train_mask = full_data.train_mask[:, split_idx]
        current_data.val_mask = full_data.val_mask[:, split_idx]
        current_data.test_mask = full_data.test_mask[:, split_idx]
        
        # Apply LePER if requested
        if args.use_leper:
            if args.use_robust:
                current_data_leper = apply_leper_robust(
                    current_data, lambda_val=args.lambda_val,
                    centering=args.centering, delta=args.huber_delta,
                    trim_ratio=args.trim_ratio
                )
            else:
                current_data_leper = apply_leper(current_data, lambda_val=args.lambda_val)
            
            # Energy analysis
            if args.analyze_energy:
                energy_results = analyze_leper_effect(current_data, current_data_leper)
                for key, value in energy_results.items():
                    energy_stats[key].append(value)
                    
            current_data = current_data_leper
        
        current_data = current_data.to(device)
        
        # Create model with dataset-specific configuration
        model = create_model(args.model, num_features, args.hidden_dim, 
                           num_classes, args.dropout, device, args.dataset)
        
        # Optimizer setup
        if args.model.lower() == 'gat':
            optimizer = torch.optim.Adam(
                model.parameters(), lr=0.005, weight_decay=args.weight_decay
            )
        else:
            # 论文要求 MLP 的 weight_decay 为 0
            wd = 0 if args.model.lower() == 'mlp' else args.weight_decay
            optimizer = torch.optim.Adam(
                model.parameters(), lr=args.lr, weight_decay=wd

            )
        
        criterion = torch.nn.CrossEntropyLoss()
        
        # Training setup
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
        
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                
                # Forward pass - simplified for GAT
                out = model(batch.x, batch.edge_index, 
                           getattr(batch, 'edge_weight', None))
                
                if hasattr(batch, 'batch_size'):
                    loss = criterion(out[:batch.batch_size], batch.y[:batch.batch_size])
                else:
                    loss = criterion(out[batch.train_mask], batch.y[batch.train_mask])
                
                loss.backward()
                optimizer.step()
            
            # Evaluation - simplified
            val_acc, test_acc = evaluate(model, current_data)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= args.patience:
                break
        
        print(f"Split {split_idx:02d} | Test Acc: {best_test_acc:.4f}")
        test_accuracies.append(best_test_acc)
    
    # Final statistics
    mean_acc = np.mean(test_accuracies)
    std_acc = np.std(test_accuracies)
    
    print("\n" + "=" * 70)
    print("Final Results:")
    print(f"Mean Test Accuracy: {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")
    
    if args.analyze_energy and energy_stats:
        print("\nEnergy Analysis:")
        for key in ['energy_reduction_pct', 'local_heterophily_correlation']:
            if key in energy_stats:
                values = energy_stats[key]
                print(f"{key}: {np.mean(values):.3f} ± {np.std(values):.3f}")
    
    print("=" * 70 + "\n")
    
    return mean_acc, std_acc


def evaluate_gat(model, data, beta=0.0):
    """Evaluate GAT model with LePER beta parameter."""
    model.eval()
    with torch.no_grad():
        edge_weight = getattr(data, 'edge_weight', None)
        out = model(data.x, data.edge_index, edge_weight, beta=beta)
        pred = out.argmax(dim=1)
        
        val_correct = (pred[data.val_mask] == data.y[data.val_mask]).sum()
        val_acc = int(val_correct) / int(data.val_mask.sum())
        
        test_correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
        test_acc = int(test_correct) / int(data.test_mask.sum())
        
    return val_acc, test_acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enhanced LePER Experiments')
    
    # Basic settings
    parser.add_argument('--seed', type=int, default=47, help='Random seed')
    parser.add_argument('--dataset', type=str, default='Wisconsin',
                       help='Dataset: Texas, Wisconsin, Cornell, Chameleon, Squirrel, Actor')
    parser.add_argument('--model', type=str, default='MLP',
                       help='Model: MLP、GCN, GraphSAGE, GAT, APPNP')
    parser.add_argument('--num_runs', type=int, default=10, help='Number of runs')
    
    # Model hyperparameters
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=0)
    
    # LePER settings
    parser.add_argument('--use_leper', action='store_true', help='Use LePER')
    parser.add_argument('--lambda_val', type=float, default=0.5, help='Lambda for LePER')
    parser.add_argument('--beta', type=float, default=0.5, help='Beta for GAT logit bias')
    
    # Robust LePER settings
    parser.add_argument('--use_robust', action='store_true', help='Use robust LePER')
    parser.add_argument('--centering', type=str, default='mean',
                       choices=['mean', 'huber', 'trimmed'])
    parser.add_argument('--huber_delta', type=float, default=1.0)
    parser.add_argument('--trim_ratio', type=float, default=0.1)
    
    # Analysis settings
    parser.add_argument('--analyze_energy', action='store_true', 
                       help='Perform energy analysis')
    
    args = parser.parse_args()
    
    # Set seed
    if args.seed is not None:
        set_seed(args.seed)
    
    # Optimal hyperparameters (from paper)
    optimal_params = {
        'texas': {'lambda': 0.5, 'beta': 0.5},
        'wisconsin': {'lambda': 0.5, 'beta': 0.5},
        'cornell': {'lambda': 0.5, 'beta': 0.5},
        'chameleon': {'lambda': 0.5, 'beta': 0.5},
        'squirrel': {'lambda': 0.5, 'beta': 0.5},
        'actor': {'lambda': 0.5, 'beta': 0.5},
    }
    
    dataset_lower = args.dataset.lower()
    if dataset_lower in optimal_params:
        if args.lambda_val == 0.5:  # Use optimal if not specified
            args.lambda_val = optimal_params[dataset_lower]['lambda']
        if args.beta == 0.5 and args.model.lower() == 'gat':
            args.beta = optimal_params[dataset_lower]['beta']
    
    print(f"\n{'#' * 70}")
    print(f"### Enhanced LePER Experiments on {args.dataset.upper()} ###")
    print(f"{'#' * 70}")
    
    # Run baseline
    print("\n--- Baseline (No LePER) ---")
    baseline_args = argparse.Namespace(**vars(args))
    baseline_args.use_leper = False
    baseline_acc, baseline_std = run_experiment_enhanced(baseline_args)
    
    # Run with LePER
    print("\n--- With LePER ---")
    leper_args = argparse.Namespace(**vars(args))
    leper_args.use_leper = True
    leper_acc, leper_std = run_experiment_enhanced(leper_args)
    
    # Summary
    improvement = (leper_acc - baseline_acc) * 100
    print(f"\n{'='*70}")
    print(f"SUMMARY for {args.dataset} with {args.model}:")
    print(f"Baseline: {baseline_acc*100:.2f}% ± {baseline_std*100:.2f}%")
    print(f"LePER:    {leper_acc*100:.2f}% ± {leper_std*100:.2f}%")
    print(f"Improvement: {improvement:+.2f} percentage points")
    print(f"{'='*70}") 