# MINLP-GCN

Construct Graph Convolutional Networks (GCN) and classical machine learning models for learning algorithmic decisions in Mixed-Integer Nonlinear Programming (MINLP) solvers.

This pipeline trains classifiers (Random Forest, SVM, Logistic Regression, Neural Network, ALAMO, and GCN) to predict which solver configuration performs better on a given MINLP instance, based on instance features and graph structure.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Setup](#setup)
- [Demo Quickstart](#demo-quickstart)
- [Data Preparation](#data-preparation)
  - [1. Model Graph Files](#1-model-graph-files)
  - [2. Feature Files](#2-feature-files)
  - [3. Trace Files](#3-trace-files)
- [Pipeline Overview](#pipeline-overview)
  - [Step 1: Parse and Compress Graph Data](#step-1-parse-and-compress-graph-data)
  - [Step 2: Train Classical Models (RF / LR / SVM / NN)](#step-2-train-classical-models-rf--lr--svm--nn)
  - [Step 3: Train GCN Model](#step-3-train-gcn-model)
  - [Step 4: Run Comparison Experiments](#step-4-run-comparison-experiments)
  - [Step 5: Cross Validation](#step-5-cross-validation)
- [Writing Your Own Experiment](#writing-your-own-experiment)
- [Dependencies](#dependencies)

---

## Project Structure

```
minlp-gcn-clean/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── core/                    # Core infrastructure
│   │   ├── argparser.py         # Command-line argument parser and global config
│   │   ├── constant.py          # Enum types (NodeType, OperatorType, AlgorithmType, etc.)
│   │   ├── graph.py             # MINLPGraph data structure (Node, Edge, adjacency)
│   │   └── parser.py            # Parser for model graph files ($V/$C/$O format)
│   ├── gcn/                     # Graph Convolutional Network module
│   │   ├── model.py             # GCN architecture (bipartite convolution, attention pooling)
│   │   ├── train.py             # GCN training loop with early stopping
│   │   ├── server_main.py       # Main entry point for GCN training on server
│   │   ├── main.py              # Local debugging entry point for GCN
│   │   ├── utils.py             # Data loading, preprocessing, pickle I/O, loss functions
│   │   ├── visualization.py     # Validation plots and t-SNE embedding visualization
│   │   └── analyze.py           # Post-training analysis of a saved GCN checkpoint
│   ├── classical/               # Classical ML classifiers module
│   │   ├── main.py              # Entry point for classical model training
│   │   ├── train.py             # Training orchestration (feature analysis + classification)
│   │   └── utils.py             # Feature I/O, trace reading, RF/SVM/LR/NN/ALAMO training
│   ├── experiment/              # Experiment and evaluation framework
│   │   ├── algorithm.py         # Algorithm wrapper (train + predict for any model type)
│   │   ├── experiment.py        # Experiment runner (load data, run algorithms, evaluate)
│   │   ├── crossValidation.py   # Stratified K-fold cross validation
│   │   ├── utils.py             # Scoring, ROC curves, dataset preparation from trace files
│   │   ├── allminlp_probe.py    # Example: MINLP probing decision
│   │   ├── allnlp_probe.py      # Example: NLP probing decision
│   │   └── demo.py              # Demo experiment using synthetic data
│   └── alamo/                   # ALAMO surrogate model integration
│       ├── alamoapi.py          # AlamoModel wrapper class
│       ├── almain.py            # ALAMO main driver (write .alm, call ALAMO, read .lst)
│       ├── almexec.py           # ALAMO executable caller
│       └── almplot.py           # ALAMO result plotting
└── test/
    ├── __init__.py
    ├── loadgraphs.py            # Utility to parse model graphs and save as compressed pickles
    ├── generate_demo_data.py    # Generate synthetic demo data for the pipeline
    ├── example.txt              # Example model graph file demonstrating the $V/$C/$O format
    ├── unittests.py             # Unit tests
    └── data/
        ├── demo/                     # Synthetic demo data (included)
        │   └── modelgraph/demo/      # 20 synthetic .graph files
        ├── feature/                  # Place your feature files here
        │   ├── feature_outline.csv   # Demo feature schema (included)
        │   └── feature_demo.dat      # Demo feature values (included)
        ├── trace/                    # Place your solver trace files here
        │   ├── demo_configA          # Demo trace file: baseline config (included)
        │   └── demo_configB          # Demo trace file: alternative config (included)
        └── graph/                    # Compressed graph pickles will be generated here
            └── .gitkeep
```

---

## Setup

### 1. Clone the repository

```bash
git clone <repository_url>
cd minlp-gcn-clean
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up the Python path

```bash
export PYTHONPATH=/path/to/minlp-gcn-clean:/path/to/minlp-gcn-clean/src/gcn:$PYTHONPATH
```

> **Note:** The `src/gcn/server_main.py` imports `model` and `visualization` as sibling modules, so `src/gcn` must be on the Python path.

---

## Demo Quickstart

Synthetic demo data is included so you can verify the pipeline works before preparing your own data. The demo uses 20 small synthetic MINLP instances with fabricated features and trace files.

### Step 1: Parse demo graph files into compressed pickles

```bash
python test/loadgraphs.py \
    --graph_raw_path "test/data/demo/modelgraph/demo/" \
    --graph_path "test/data/graph" \
    --lib demo \
    demo_configA demo_configB
```

### Step 2: Train classical models on demo data

```bash
python src/classical/main.py \
    --keepNaive --disableGridSearch --disablePCA \
    --feature_path "test/data/feature" \
    --feature_file "feature_demo.dat" \
    --trace_path "test/data/trace" \
    --classical_model_path "src/classical/result" \
    --default_trace_file "demo_configA" \
    --min_id 2 --max_id 10 \
    demo_configA demo_configB
```

### Step 3: Run cross-validation experiment

```bash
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
```

This runs 2 rounds of 2-fold cross validation comparing Random Forest, Neural Network, and Logistic Regression against baseline classifiers on the demo data.

> **Note:** The demo dataset is small (20 instances) and uses synthetic features, so classification performance is not meaningful — it only verifies the pipeline runs correctly. To regenerate or customize the demo data, run `python test/generate_demo_data.py`.

---

## Data Preparation

The pipeline requires three types of input data. Demo data is included for testing (see [Demo Quickstart](#demo-quickstart)). To run your own experiments, prepare the following files following the same formats as the demo data.

### 1. Model Graph Files

**Location:** Use `--graph_raw_path` to specify, or place under `~/testlibs/Testlibs/modelgraph/{library_name}/`.

Each MINLP instance needs a `.graph` file describing its structure as a tripartite graph of variables, constraints, and operators. See `test/example.txt` and `test/data/demo/modelgraph/demo/` for format examples.

The file uses three sections (`$V` for variables, `$C` for constraints, `$O` for operators). Refer to `src/core/parser.py` for the full parsing specification.

### 2. Feature Files

**Location:** `test/data/feature/`

#### a. Feature outline (`feature_outline.csv`)

A CSV with two columns (`ID`, `Feature`) that maps feature IDs to feature names. IDs 0 and 1 are reserved for library name and problem name respectively; remaining IDs are numeric features. See the included `feature_outline.csv` for a demo example.

#### b. Feature data file

A comma-separated file where each row is one instance:
- Column 0: library name
- Column 1: problem name (used as the row index)
- Remaining columns: feature values corresponding to the IDs in `feature_outline.csv`

See `feature_demo.dat` for a demo example. Set the file name via `--feature_file` and the feature ID range via `--min_id` / `--max_id`.

### 3. Trace Files

**Location:** `test/data/trace/`

Trace files record solver performance for each instance under a specific configuration. Each line is a comma-separated record for one instance. The parser expects a header offset (`h=21`) before the data fields. See `test/data/trace/demo_configA` for a demo example and `src/gcn/utils.py::readTraceFile` for the parsing logic.

For binary classification, provide **two trace files** (one per solver configuration) plus a **default trace file** (`--default_trace_file`). The pipeline labels each instance based on which configuration is faster. Ties are filtered out.

---

## Pipeline Overview

### Step 1: Parse and Compress Graph Data

Convert model graph text files into compressed pickle files for efficient loading during training:

```bash
cd /path/to/minlp-gcn-clean
python test/loadgraphs.py --graph_path "test/data/graph"
```

> **Tip:** Use `--graph_raw_path` and `--lib` to specify your graph file location and library name. For example: `python test/loadgraphs.py --graph_raw_path "path/to/your/graphs" --graph_path "test/data/graph" --lib mylib`

The script reads `.graph` files from the specified path, parses each into a tripartite graph, converts it to tensor representation (variable features, constraint features, operator features, adjacency matrices), and saves as compressed pickles under `test/data/graph/{lib}/`.

### Step 2: Train Classical Models (RF / LR / SVM / NN)

#### a. Extract and store features for comparison

```bash
python src/classical/main.py \
    --keepNaive \
    --disableGridSearch \
    --feature_path "test/data/feature" \
    --trace_path "test/data/trace" \
    --classical_model_path "src/classical/result" \
    {trace_file_default} {trace_file_alternative}

mv src/classical/result/dataset.csv src/classical/result/{your_feature_name}.csv
```

#### b. Grid search for Random Forest

```bash
python src/classical/main.py \
    --feature_path "test/data/feature" \
    --trace_path "test/data/trace" \
    --classical_model_path "src/classical/result" \
    {trace_file_default} {trace_file_alternative}
```

Check the best `{weight, delta}` parameter from the output, then save the best model:

```bash
python src/classical/main.py \
    --feature_path "test/data/feature" \
    --trace_path "test/data/trace" \
    --w {best_weight} --d {best_delta} \
    --only_show_best_model --save_model \
    --classical_model_path "src/classical/result" \
    --output_model_file {your_model_name} \
    {trace_file_default} {trace_file_alternative}
```

#### c. Train other classifiers (LR / SVM / NN)

```bash
python src/classical/main.py \
    --save_model \
    --feature_path "test/data/feature" \
    --trace_path "test/data/trace" \
    --classical_model_path "src/classical/result" \
    --train_method {LR|SVM|NN} \
    --output_model_file {your_model_name} \
    {trace_file_default} {trace_file_alternative}
```

Trained models are saved as `.pkl.gz` files in the classical model path.

### Step 3: Train GCN Model

```bash
python src/gcn/server_main.py \
    --trace_path "test/data/trace" \
    --graph_path "test/data/graph" \
    --lib {library} \
    --checkpoint_path "src/gcn/model_checkpoint" \
    --max_instance_mb_size 1 \
    {trace_file_default} {trace_file_alternative}

mv src/gcn/model_checkpoint/{best_checkpoint.pth} src/gcn/model_checkpoint/{your_gcn_model.pth}
```

Key GCN hyperparameters (see `src/core/argparser.py` for all options):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--embed_dim` | 40 | GCN embedding dimension |
| `--dropout` | 0.1 | Dropout rate |
| `--lr` | 1e-3 | Learning rate |
| `--weight_decay` | 5e-3 | L2 regularization |
| `--patience` | 100 | Early stopping patience |
| `--epochs` | 5000 | Maximum training epochs |
| `--max_instance_mb_size` | 0.1 | Max compressed graph size (MB) to include |
| `--train_proportion_per_class` | 0.35 | Training set proportion |
| `--checkpoint_save_freq` | 50 | Save checkpoint every N epochs |
| `--loss_function_type` | 1 | 1=standard BCE, 2=weighted, 3=blend |
| `--with_global_features` | False | Include global instance features (GCN_VCOP mode) |

### Step 4: Run Comparison Experiments

Run a one-shot experiment comparing trained models:

```bash
python src/experiment/{your_experiment}.py \
    --classical_model_path src/classical/result \
    --classical_feature_path src/classical/result \
    --trace_path test/data/trace \
    --checkpoint_path src/gcn/model_checkpoint \
    --graph_path test/data/graph \
    --output_feature_file {your_feature_file.csv}
```

### Step 5: Cross Validation

For rigorous evaluation, use stratified K-fold cross validation:

```bash
python src/experiment/{your_experiment}.py \
    --feature_path "test/data/feature" \
    --trace_path "test/data/trace" \
    --graph_path "test/data/graph" \
    --lib {library} \
    --checkpoint_path "src/gcn/model_checkpoint" \
    --classical_model_path "src/classical/result" \
    --classical_feature_path "src/classical/result" \
    --output_feature_file "{your_feature_file.csv}" \
    --max_instance_mb_size 1 \
    --roc \
    --cross_validation \
    --cv_round {num_rounds} \
    --cv_fold {num_folds} \
    --patience 50
```

The cross validation framework:
1. Parses all instances and labels from trace files
2. Filters tied instances (where no configuration is clearly better)
3. Performs stratified K-fold splits
4. Trains all specified algorithms on each fold
5. Evaluates on the held-out test fold
6. Aggregates results across all rounds and folds

---

## Writing Your Own Experiment

Create a new Python script under `src/experiment/`. Example template:

```python
from src.core.argparser import *
from src.core.constant import AlgorithmType
from src.experiment.crossValidation import *

if __name__ == "__main__":
    # Define the library and trace files
    config.lib = "your_library"
    config.trace_files = ["trace_default", "trace_alternative"]

    # Choose which algorithms to compare
    algo_types = [
        AlgorithmType.BEST,              # Virtual best (oracle)
        AlgorithmType.DEFAULT_CLASS_ZERO, # Always predict class 0
        AlgorithmType.DEFAULT_CLASS_ONE,  # Always predict class 1
        AlgorithmType.RF,                 # Random Forest
        AlgorithmType.NN,                 # Neural Network
        AlgorithmType.LR,                 # Logistic Regression
        AlgorithmType.GCN_VCO,            # GCN (graph features only)
        AlgorithmType.GCN_VCOP,           # GCN (graph + global features)
    ]
    algo_paths = [
        "best_name", "zero_name", "one_name",
        "rf_model_name", "nn_model_name", "lr_model_name",
        "gcn_model_name", "gcnp_model_name"
    ]

    # Run cross validation or one-shot experiment
    if config.cross_validation:
        cross_validation(config, algo_types)
    else:
        eval_matrix = run_one_round(config, algo_types, algo_paths)
```

Available algorithm types:
- `AlgorithmType.BEST` — Virtual best (oracle, always picks the fastest)
- `AlgorithmType.DEFAULT_CLASS_ZERO` / `DEFAULT_CLASS_ONE` — Trivial baselines
- `AlgorithmType.CONSTANT` — Always predicts a fixed class (for multi-class)
- `AlgorithmType.RF` — Random Forest
- `AlgorithmType.SVM` — Support Vector Machine
- `AlgorithmType.LR` — Logistic Regression
- `AlgorithmType.NN` — Neural Network (MLP)
- `AlgorithmType.ALAMO` — ALAMO surrogate model (requires ALAMO installation)
- `AlgorithmType.GCN_VCO` — GCN using only graph structure (V-C-O features)
- `AlgorithmType.GCN_VCOP` — GCN using graph structure + global instance features

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | GCN model, tensor operations, training |
| `numpy`, `pandas` | Data manipulation |
| `scikit-learn` | Classical ML models, cross validation, metrics |
| `scikit-multilearn` | Iterative stratification for multi-label splits |
| `matplotlib` | Plotting (ROC curves, validation curves, t-SNE) |
| `networkx` | Graph visualization |
| `scipy` | Interpolation for ROC curve smoothing |
| `pydotplus` | Decision tree visualization |
| `dill` | Model serialization |
| `alamopy` | ALAMO surrogate modeling (optional, requires ALAMO solver) |

> **Note:** ALAMO-related features (`AlgorithmType.ALAMO`) require a licensed ALAMO installation. If you do not have ALAMO, simply remove it from your experiment's `algo_types` list.
