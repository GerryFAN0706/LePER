#!/bin/bash
# Run all experiments for LePER paper reproduction

DATASETS="Texas Wisconsin Cornell Chameleon Squirrel Actor"
MODELS="GCN GraphSAGE GAT APPNP"

echo "Starting LePER experiments..."
echo "================================"

# Create results directory
mkdir -p results

# Run experiments for each dataset and model
for dataset in $DATASETS; do
    echo ""
    echo "Processing dataset: $dataset"
    echo "--------------------------------"
    
    for model in $MODELS; do
        echo "Running $model on $dataset..."
        
        # Run enhanced version with energy analysis
        python main_enhanced.py \
            --dataset $dataset \
            --model $model \
            --use_leper \
            --analyze_energy \
            --seed 42 \
            > "results/${dataset}_${model}_enhanced.log" 2>&1
        
        echo "Completed $model on $dataset"
    done
done

echo ""
echo "Running hyperparameter search for key configurations..."
echo "--------------------------------"

# Run hyperparameter search for some key configurations
for dataset in Texas Wisconsin Chameleon; do
    for model in GCN GAT; do
        echo "Hyperparameter search: $model on $dataset..."
        
        python hyperparameter_search.py \
            --dataset $dataset \
            --model $model \
            --use_robust \
            --seed 42 \
            > "results/hyperparam_${dataset}_${model}.log" 2>&1
    done
done

echo ""
echo "All experiments completed!"
echo "Results saved in ./results/" 