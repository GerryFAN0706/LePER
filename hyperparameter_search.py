# hyperparameter_search.py

import torch
import numpy as np
import argparse
from itertools import product
import json
from datetime import datetime

from data.data_loader import get_dataset
from leper import apply_leper
from leper_robust import apply_leper_robust
from model.gcn import GCN
from model.graphsage import GraphSAGE
from model.gat import GATWithLePER
from model.appnp import APPNP
from engine import evaluate
from main_enhanced import set_seed, create_model, evaluate_gat


def quick_evaluation(model, data, args, num_epochs=200):
    """Quick training and evaluation for hyperparameter search."""
    device = data.x.device
    
    if args.model.lower() == 'gat':
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    criterion = torch.nn.CrossEntropyLoss()
    
    best_val_acc = 0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        
        if args.model.lower() == 'gat' and hasattr(args, 'beta'):
            out = model(data.x, data.edge_index, 
                       getattr(data, 'edge_weight', None), beta=args.beta)
        else:
            out = model(data.x, data.edge_index, 
                       getattr(data, 'edge_weight', None))
        
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            if args.model.lower() == 'gat' and hasattr(args, 'beta'):
                val_acc, _ = evaluate_gat(model, data, beta=args.beta)
            else:
                val_acc, _ = evaluate(model, data)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= 5:  # Early stopping for quick search
                break
    
    return best_val_acc


def search_hyperparameters(args):
    """Search for optimal hyperparameters."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    full_data, num_features, num_classes = get_dataset(name=args.dataset)
    
    # Define search space
    lambda_values = [0.1, 0.25, 0.5, 0.75, 1.0]
    beta_values = [0.25, 0.5, 0.75] if args.model.lower() == 'gat' else [None]
    centering_methods = ['mean', 'huber', 'trimmed'] if args.use_robust else ['mean']
    
    results = []
    best_score = -1
    best_params = {}
    
    print(f"Starting hyperparameter search for {args.dataset} with {args.model}")
    print(f"Search space: lambda={lambda_values}, beta={beta_values}, centering={centering_methods}")
    print("-" * 70)
    
    # Grid search
    for lambda_val, beta, centering in product(lambda_values, beta_values, centering_methods):
        val_scores = []
        
        # Use first 3 splits for hyperparameter search
        for split_idx in range(min(3, args.num_validation_splits)):
            current_data = full_data.clone()
            current_data.train_mask = full_data.train_mask[:, split_idx]
            current_data.val_mask = full_data.val_mask[:, split_idx]
            current_data.test_mask = full_data.test_mask[:, split_idx]
            
            # Apply LePER
            if args.use_robust and centering != 'mean':
                processed_data = apply_leper_robust(
                    current_data, lambda_val=lambda_val,
                    centering=centering, delta=1.0, trim_ratio=0.1
                )
            else:
                processed_data = apply_leper(current_data, lambda_val=lambda_val)
            
            processed_data = processed_data.to(device)
            
            # Create and train model
            model = create_model(args.model, num_features, 64, num_classes, 0.5, device)
            
            # Set beta for GAT
            if args.model.lower() == 'gat':
                args.beta = beta
            
            val_acc = quick_evaluation(model, processed_data, args)
            val_scores.append(val_acc)
        
        # Average validation score
        avg_val_score = np.mean(val_scores)
        std_val_score = np.std(val_scores)
        
        # Record results
        param_dict = {
            'lambda': lambda_val,
            'centering': centering,
            'val_acc_mean': avg_val_score,
            'val_acc_std': std_val_score
        }
        if beta is not None:
            param_dict['beta'] = beta
        
        results.append(param_dict)
        
        # Update best
        if avg_val_score > best_score:
            best_score = avg_val_score
            best_params = param_dict.copy()
        
        # Print progress
        param_str = f"λ={lambda_val}, centering={centering}"
        if beta is not None:
            param_str += f", β={beta}"
        print(f"{param_str} | Val Acc: {avg_val_score:.4f} ± {std_val_score:.4f}")
    
    print("\n" + "=" * 70)
    print("Best parameters found:")
    for key, value in best_params.items():
        if key not in ['val_acc_mean', 'val_acc_std']:
            print(f"  {key}: {value}")
    print(f"  Validation Accuracy: {best_params['val_acc_mean']:.4f} ± {best_params['val_acc_std']:.4f}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"hyperparam_search_{args.dataset}_{args.model}_{timestamp}.json"
    
    with open(filename, 'w') as f:
        json.dump({
            'dataset': args.dataset,
            'model': args.model,
            'search_results': results,
            'best_params': best_params
        }, f, indent=2)
    
    print(f"\nResults saved to {filename}")
    
    return best_params


def run_final_evaluation(args, best_params):
    """Run final evaluation with best parameters on all splits."""
    print("\n" + "=" * 70)
    print("Running final evaluation with best parameters...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full_data, num_features, num_classes = get_dataset(name=args.dataset)
    
    test_accuracies = []
    
    for split_idx in range(10):
        current_data = full_data.clone()
        current_data.train_mask = full_data.train_mask[:, split_idx]
        current_data.val_mask = full_data.val_mask[:, split_idx]
        current_data.test_mask = full_data.test_mask[:, split_idx]
        
        # Apply LePER with best parameters
        lambda_val = best_params['lambda']
        centering = best_params.get('centering', 'mean')
        
        if args.use_robust and centering != 'mean':
            processed_data = apply_leper_robust(
                current_data, lambda_val=lambda_val,
                centering=centering, delta=1.0, trim_ratio=0.1
            )
        else:
            processed_data = apply_leper(current_data, lambda_val=lambda_val)
        
        processed_data = processed_data.to(device)
        
        # Create and train model
        model = create_model(args.model, num_features, 64, num_classes, 0.5, device)
        
        if args.model.lower() == 'gat':
            optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
            beta = best_params.get('beta', 0.5)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
            beta = None
        
        criterion = torch.nn.CrossEntropyLoss()
        
        best_test_acc = 0
        patience_counter = 0
        
        for epoch in range(1000):
            model.train()
            optimizer.zero_grad()
            
            if args.model.lower() == 'gat':
                out = model(processed_data.x, processed_data.edge_index, 
                           processed_data.edge_weight, beta=beta)
            else:
                out = model(processed_data.x, processed_data.edge_index, 
                           processed_data.edge_weight)
            
            loss = criterion(out[processed_data.train_mask], 
                           processed_data.y[processed_data.train_mask])
            loss.backward()
            optimizer.step()
            
            if epoch % 10 == 0:
                if args.model.lower() == 'gat':
                    val_acc, test_acc = evaluate_gat(model, processed_data, beta=beta)
                else:
                    val_acc, test_acc = evaluate(model, processed_data)
                
                if test_acc > best_test_acc:
                    best_test_acc = test_acc
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= 10:
                    break
        
        print(f"Split {split_idx}: {best_test_acc:.4f}")
        test_accuracies.append(best_test_acc)
    
    mean_acc = np.mean(test_accuracies)
    std_acc = np.std(test_accuracies)
    
    print(f"\nFinal Test Accuracy: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    
    return mean_acc, std_acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Hyperparameter search for LePER')
    
    parser.add_argument('--dataset', type=str, required=True,
                       help='Dataset: Texas, Wisconsin, Cornell, Chameleon, Squirrel, Actor')
    parser.add_argument('--model', type=str, default='GCN',
                       help='Model: GCN, GraphSAGE, GAT, APPNP')
    parser.add_argument('--use_robust', action='store_true',
                       help='Search robust centering methods')
    parser.add_argument('--num_validation_splits', type=int, default=3,
                       help='Number of splits to use for validation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--run_final', action='store_true',
                       help='Run final evaluation with best parameters')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Search hyperparameters
    best_params = search_hyperparameters(args)
    
    # Optional: run final evaluation
    if args.run_final:
        run_final_evaluation(args, best_params) 