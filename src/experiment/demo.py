"""
Demo experiment using synthetic data.

This script runs a cross-validation experiment on the demo dataset to verify
that the full pipeline works correctly. It uses only classical ML models
(RF, LR, NN) since GCN requires pre-compressed graph pickles.

Usage (from project root):
    python src/experiment/demo.py \
        --feature_path "test/data/feature" \
        --feature_file "feature_demo.dat" \
        --trace_path "test/data/trace" \
        --graph_raw_path "test/data/demo/modelgraph/demo" \
        --graph_path "test/data/graph" \
        --lib demo \
        --classical_model_path "src/classical/result" \
        --classical_feature_path "src/classical/result" \
        --default_trace_file "demo_configA" \
        --min_id 2 --max_id 10 \
        --num_p_features 8 \
        --max_instance_mb_size 1 \
        --disablePCA \
        --cross_validation \
        --cv_round 2 --cv_fold 2 \
        --patience 50 \
        demo_configA demo_configB
"""

from src.core.argparser import *
from src.core.constant import AlgorithmType
from src.experiment.crossValidation import *

if __name__ == "__main__":
    config.lib = "demo"
    config.trace_files = ["demo_configA", "demo_configB"]
    config.disableGridSearch = True
    config.roc = True

    algo_types = [
        AlgorithmType.BEST,
        AlgorithmType.DEFAULT_CLASS_ZERO,
        AlgorithmType.DEFAULT_CLASS_ONE,
        AlgorithmType.RF,
        AlgorithmType.NN,
        AlgorithmType.LR,
    ]
    algo_paths = [
        "best_demo", "zero_demo", "one_demo",
        "rf_demo", "nn_demo", "lr_demo",
    ]

    if config.cross_validation:
        cross_validation(config, algo_types)
    else:
        eval_matrix = run_one_round(config, algo_types, algo_paths)
