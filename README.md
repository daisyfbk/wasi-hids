# wasi_hids

Machine learning-based vulnerability detection in WebAssembly using WASI execution traces.

WebAssembly (WASM) is increasingly used in server-side and edge environments as a lightweight isolation mechanism. Modules interact with the host through the WebAssembly System Interface (WASI), a capability-based interface that restricts resource access. However, capability enforcement does not determine whether a module uses its permitted resources in a benign way — vulnerabilities inside the module may affect the sequence, arguments, or return values of otherwise legitimate WASI calls. This makes the host-module boundary a useful observation point for machine learning-based vulnerability detection.

This project compiles snippets from the NIST Juliet C/C++ test suite into benign and vulnerable WASM variants, producing 91,650 WASI execution traces across 52 CWE categories. Three complementary trace representations are derived: global statistical aggregates, flattened sequential matrices, and TF-IDF token-based encodings. Three conventional classifiers (Random Forest, XGBoost, LightGBM) and a stacked Mixture of Experts (MoE) architecture are trained and evaluated. Using the combined representation, the MoE achieves an F1-score of 0.942.

## Setup

```bash
pip install -e .
```

Scripts must be run as modules from the **repository root** (not as bare files):

```bash
python -m src.data.build_datasets ...    # correct
python src/data/build_datasets.py ...   # wrong — fails with ModuleNotFoundError
```

## Replication

### Step 1 — Prepare the processed datasets

Prebuilt datasets (balanced and unbalanced) are included in the repository under `datasets/processed/` and are ready to use:

```
datasets/processed/
├── balanced/
│   ├── globals/dataset.pkl               # Exp 1 — global statistical features
│   ├── tfidf/dataset.pkl                 # Exp 2 — TF-IDF token features
│   ├── flat_seq_plus_globals/dataset.pkl # Exp 4 — flat sequential + global
│   └── combined/dataset.pkl             # Exp 5 — all three representations merged
└── unbalanced/
    └── ...                               # same structure, used by MoE
```

**Balanced** datasets use a 60/20/20 train/val/test split and cap training executions at 100 per label per CWE — used by the global classifiers (RF, XGBoost, LightGBM). **Unbalanced** datasets use a 40/40/20 split (`val_size=0.4`) and preserve the natural class distribution — the larger "val" partition serves as the disjoint meta-model training set for the MoE.

#### Rebuilding from the raw parsed pickle

To regenerate the datasets from the raw execution-log pickle instead:

```bash
# Unbalanced (for MoE)
python -W ignore -m src.data.build_datasets \
  --input_path datasets/pickles/wasmtime_dataframe.pkl \
  --output_path datasets/processed/unbalanced/ \
  --min_executions 70 \
  --max_len 10 \
  --random_state 42 \
  --test_size 0.2 \
  --val_size 0.4 \
  --cwe_to_exclude excluded_cwe.txt \
  --tfidf-features tfidf_feats.json \
  --tfidf-top-k 50

# Balanced (for RF / XGBoost / LightGBM)
python -W ignore -m src.data.build_datasets \
  --input_path datasets/pickles/wasmtime_dataframe.pkl \
  --output_path datasets/processed/balanced/ \
  --min_executions 70 \
  --max_len 10 \
  --max_per_label 100 \
  --random_state 42 \
  --test_size 0.2 \
  --val_size 0.2 \
  --cwe_to_exclude excluded_cwe.txt \
  --tfidf-features tfidf_feats.json \
  --tfidf-top-k 50
```

Both commands write `globals/`, `tfidf/`, `flat_seq_plus_globals/`, and `combined/` subdirectories under the specified output path, each containing a `dataset.pkl`.

---

### Step 2 — Train the global classifiers (RF, XGBoost, LightGBM)

The paper defines five experimental configurations based on which representations are used:

| Exp | Representation | Config suffix |
|-----|----------------|---------------|
| 1 | Global statistical features only | `globals_only.yml` |
| 2 | TF-IDF token features only | `tfidf_only.yml` |
| 3 | TF-IDF + global features | `tfidf_globals.yml` |
| 4 | Flat sequential matrix + global features | `flat_seq_globals.yml` |
| 5 | Combined (all three representations) | `combined.yml` |

All use the **balanced** datasets. Pre-tuned configs for all five experiments and all three classifiers are in `experiments/`:

```bash
# Random Forest
for exp in globals_only tfidf_only tfidf_globals flat_seq_globals combined; do
    python -W ignore -m src.training.train_rf --config experiments/random_forest/${exp}.yml
done

# XGBoost
for exp in globals_only tfidf_only tfidf_globals flat_seq_globals combined; do
    python -W ignore -m src.training.train_xgboost --config experiments/xgboost/${exp}.yml
done

# LightGBM
for exp in globals_only tfidf_only tfidf_globals flat_seq_globals combined; do
    python -W ignore -m src.training.train_lgbm --config experiments/lightgbm/${exp}.yml
done
```

Or run a single experiment:

```bash
python -W ignore -m src.training.train_rf --config experiments/random_forest/combined.yml
```

---

### Step 3 — Train the Mixture of Experts

The MoE uses the **unbalanced** datasets. It trains per-CWE LightGBM expert models on one subset, then trains an XGBoost meta-classifier on expert predictions over a disjoint subset:

```bash
for exp in globals_only tfidf_only tfidf_globals flat_seq_globals combined; do
    python -W ignore -m src.training.train_moe --config experiments/moe/${exp}.yml
done
```

Or a single run:

```bash
python -W ignore -m src.training.train_moe --config experiments/moe/combined.yml
```

---

### Step 4 — Results

Each run writes JSON results to the `output_dir` defined in the config:

```
artifacts/<model>/<experiment>/
├── results.json          # per-CWE metrics: accuracy, precision, recall, F1, ROC-AUC, FPR, FNR
└── overall_results.json  # aggregate metrics across all CWEs
```

MoE runs additionally produce `permutation_sanity_check.json` (meta-model refit on shuffled labels — should score near chance; a high score signals label leakage) and always save models to `models/`.

Pre-computed results for all experiments are already committed under `artifacts/`.

---

## Reference

### `build_datasets.py` arguments

| Argument | Default | Meaning |
|---|---|---|
| `--input_path` | *required* | Path to the raw pickled DataFrame (one row per syscall event). |
| `--output_path` | *required* | Directory under which each dataset type gets its own subfolder. |
| `--min_executions` | `0` | Drop CWEs with fewer than this many unique execution `id`s. |
| `--max_len` | `10` | Max sequence length for truncating TF-IDF docs and flat-sequence features. |
| `--max_per_label` | `0` (no limit) | Cap on train-split executions per label per CWE (set to 100 for balanced datasets). |
| `--random_state` | `42` | Seed for the train/val/test split. |
| `--test_size` | `0.2` | Fraction of executions per CWE held out for test. |
| `--val_size` | `0.0` | Fraction held out for validation (0.2 for balanced, 0.4 for unbalanced/MoE). |
| `--cwe_to_exclude` | `None` | Path to a text file with one CWE name per line to drop entirely (see `excluded_cwe.txt`). |
| `--tfidf-features` | `""` | Path to a JSON file of `TfidfVectorizer` kwargs (see `tfidf_feats.json`). Triggers building the `combined` dataset. |
| `--tfidf-top-k` | `0` (keep all) | If `> 0`, keep only the top-K TF-IDF columns ranked by chi2 against the label (fit on train split only). |
| `--one-dataset` | off | Only write the `combined` dataset, skipping the others. Requires `--tfidf-features`. |

### Training config schema (`train_rf.py` / `train_xgboost.py` / `train_lgbm.py`)

All three scripts take a single `--config` argument pointing to a YAML file. Example:

```yaml
experiment_name: "rf_globals_only"
output_dir: artifacts/random_forest/globals_only

datasets:
  globals: datasets/processed/balanced/globals/dataset.pkl
  # 1–2 entries. The key "tfidf" is special: its presence triggers on-the-fly
  # TfidfVectorizer fitting on a "docs" text column at train time (with params
  # under training.params.tfidf). For the prebuilt combined dataset use any
  # other key (e.g. "main") since TF-IDF features are already numeric columns.

training:               # fixed-hyperparameter run
  mode: full            # "full" (single model) or "per_cwe" (one-vs-rest per CWE)
  params:
    rf:                 # rf / xgboost / lgbm — matches the script
      n_estimators: 300
      ...

# OR use "tuning" for an Optuna search (mutually exclusive with "training"):
tuning:
  mode: full            # "full" or "per_cwe"
  metric: f1            # roc_auc | accuracy | f1 | precision | recall
  n_trials: 100
  save_models: false
  search_space:
    rf:
      n_estimators:
        type: range     # [min, max] or [min, max, step] — int or float
        values: [100, 1000, 100]
      max_features:
        type: choice
        values: ["sqrt", "log2"]

save_models: false      # (training mode only) write model(s) to output_dir/models/
```

### `train_moe.py` config schema

```yaml
experiment_name: "moe_combined"
output_dir: artifacts/moe/combined/
datasets:
  main: datasets/processed/unbalanced/combined/dataset.pkl

experts:
  model: lgbm                    # rf | xgboost | lgbm
  params:
    lgbm: { n_estimators: 1600, ... }

meta_model:
  model: xgboost                 # logistic_regression | random_forest | xgboost
  params:
    xgboost: { n_estimators: 3600, ... }
```

Replace `experts`/`meta_model` with `tuning.experts`/`tuning.meta_model` blocks (same `search_space`/`metric`/`n_trials` format) to run Optuna tuning instead — see `experiments/moe/tuning/` for worked examples.
