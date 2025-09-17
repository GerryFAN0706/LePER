# test_improvements.py

import torch
import argparse
from data.data_loader import get_dataset
from leper import apply_leper
from model.gcn import GCN
from model.graphsage import GraphSAGE
from model.gat_simple import SimpleGAT
from model.appnp_improved import APPNPHeterophily, ImprovedAPPNP
from engine import evaluate
from main_enhanced import set_seed


def quick_test(model_name, dataset_name, use_leper=True, num_epochs=500):
    """Quick test to verify model improvements."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    data, num_features, num_classes = get_dataset(dataset_name)
    data.train_mask = data.train_mask[:, 0]
    data.val_mask = data.val_mask[:, 0]
    data.test_mask = data.test_mask[:, 0]
    
    # Apply LePER if requested
    if use_leper:
        data = apply_leper(data, lambda_val=0.5)
    
    data = data.to(device)
    
    # Create model
    if model_name == 'gcn':
        model = GCN(num_features, 64, num_classes, dropout=0.5)
    elif model_name == 'graphsage':
        model = GraphSAGE(num_features, 64, num_classes, dropout=0.5)
    elif model_name == 'gat':
        model = SimpleGAT(num_features, 64, num_classes, heads=4, dropout=0.5)
    elif model_name == 'appnp':
        if dataset_name.lower() in ['wisconsin', 'texas', 'cornell']:
            model = APPNPHeterophily(num_features, 64, num_classes, dropout=0.5)
        else:
            model = ImprovedAPPNP(num_features, 64, num_classes, K=10, alpha=0.2, dropout=0.5)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model = model.to(device)
    
    # Train
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()
    
    best_val_acc = 0
    best_test_acc = 0
    
    for epoch in range(num_epochs):
        # Train
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, getattr(data, 'edge_weight', None))
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        # Evaluate every 10 epochs
        if epoch % 10 == 0:
            val_acc, test_acc = evaluate(model, data)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
    
    return best_test_acc


def main():
    parser = argparse.ArgumentParser(description='Test model improvements')
    parser.add_argument('--dataset', type=str, default='Wisconsin',
                       help='Dataset name')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    print(f"\nTesting models on {args.dataset}")
    print("=" * 50)
    
    models = ['gcn', 'graphsage', 'gat', 'appnp']
    
    # Test without LePER
    print("\nWithout LePER:")
    for model in models:
        acc = quick_test(model, args.dataset, use_leper=False)
        print(f"{model.upper():10s}: {acc*100:.2f}%")
    
    # Test with LePER
    print("\nWith LePER:")
    for model in models:
        acc = quick_test(model, args.dataset, use_leper=True)
        print(f"{model.upper():10s}: {acc*100:.2f}%")
    
    print("\nNote: GAT doesn't benefit from LePER edge weights")
    print("      APPNP now uses heterophily-specific settings")


if __name__ == '__main__':
    main() 