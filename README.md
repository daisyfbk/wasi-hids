# wasi_hids

ML pipeline for detecting vulnerable/malicious behavior (labeled by CWE) in WASI program execution traces.

Pipeline stages:

1. Raw `wasmtime`/`wasmer` execution logs are parsed into a single pickled DataFrame (one row per syscall event, grouped by execution `id`) — done via the notebooks in `parser_log/`, not covered here.
2. `src/data/build_datasets.py` turns that raw DataFrame into per-execution feature datasets, split into train/val/test.
3. `src/training/train_rf.py`, `train_xgboost.py`, `train_lgbm.py` train a single model (or one-vs-rest CWE experts) on a feature dataset.
4. `src/training/train_moe.py` trains per-CWE expert models and combines them with a mixture-of-experts meta-model.

All training/tuning scripts are config-driven: you write a YAML file under `experiments/<model>/` and pass it with `--config`. The files already in `experiments/` double as worked examples for every flag described below.

## Setup

The project is laid out as `src/<package>` (`data`, `training`, `parsers`, `utils`) and installed in editable mode:

```bash
pip install -e .
```

Because some modules import via `src.data.xxx` and others via `data.xxx` / `training.xxx` directly, **scripts must be run as modules from the repository root**, not invoked as bare files:

```bash
# correct
python -m src.data.build_datasets --input_path ... --output_path ...
python -m src.training.train_rf --config experiments/random_forest/globals_only.yml

# wrong — fails with "ModuleNotFoundError: No module named 'src'"
python src/data/build_datasets.py ...
```

## `build_datasets.py`

Builds feature datasets from a raw parsed-log pickle (e.g. `datasets/pickles/wasmtime_dataframe.pkl`).

```bash
python -m src.data.build_datasets \
  --input_path datasets/pickles/wasmtime_dataframe.pkl \
  --output_path datasets/processed/balanced \
  --max_per_label 100 \
  --cwe_to_exclude excluded_cwe.txt
```

Arguments:

| Argument | Default | Meaning |
|---|---|---|
| `--input_path` | *required* | Path to the raw pickled DataFrame (one row per syscall event). |
| `--output_path` | *required* | Directory under which each dataset type gets its own subfolder (see below). |
| `--min_executions` | `0` | Drop CWEs (by `filename`) with fewer than this many unique execution `id`s. |
| `--max_len` | `10` | Max sequence length used when truncating TF-IDF docs and flat-sequence features. |
| `--max_per_label` | `0` (no limit) | Cap on train-split executions per label per CWE, for balanced datasets. |
| `--random_state` | `42` | Seed for the train/val/test split. |
| `--test_size` | `0.2` | Fraction of executions per CWE held out for test. |
| `--val_size` | `0.0` | Fraction of executions per CWE held out for validation. |
| `--cwe_to_exclude` | `None` | Path to a text file with one CWE name per line to drop entirely (see `excluded_cwe.txt`). |
| `--tfidf-features` | `""` | Path to a JSON file of `TfidfVectorizer` kwargs (see `tfidf_feats.json`). If set, also builds a `combined` dataset (flat-seq + globals + TF-IDF numeric features merged). |
| `--tfidf-top-k` | `0` (keep all) | If `> 0` and `--tfidf-features` is set, keep only the top-K TF-IDF columns ranked by chi2 against the label (fit on train split only). |
| `--one-dataset` | off | If set, only the `combined` dataset is written (skips writing `tfidf`/`flat_seq_plus_globals`/`globals` separately). Requires `--tfidf-features`. |

Output: for each dataset type built, a `dataset.pkl` is written to `<output_path>/<name>/dataset.pkl`:

- `globals/` — one row per execution, aggregated global features.
- `tfidf/` — one row per execution, a `docs` text column (syscall sequence as a "document") for downstream `TfidfVectorizer` fitting, plus `label`/`id`/`filename`/`split`.
- `flat_seq_plus_globals/` — flattened per-step sequence features concatenated with global features.
- `combined/` — `flat_seq_plus_globals` with TF-IDF features (vectorized at build time, optionally chi2-selected) merged in as numeric `tfidf_0..N` columns. Only built when `--tfidf-features` is passed.

## `train_rf.py` / `train_xgboost.py` / `train_lgbm.py`

Each takes a single argument:

```bash
python -m src.training.train_rf --config experiments/random_forest/globals_only.yml
```

### Config schema

```yaml
experiment_name: "rf_globals_only"
output_dir: artifacts/random_forest/globals_only

datasets:
  globals: datasets/processed/balanced/globals/dataset.pkl   # any key name, except "tfidf" is special (see below)

training:               # use this for a fixed-hyperparameter run...
  mode: full             # "full" (one model) or "per_cwe" (one model per CWE, eval'd one-vs-rest)
  params:
    rf:                  # rf / xgboost / lgbm — matches the script
      n_estimators: 300
      ...

tuning:                  # ...or this for an Optuna hyperparameter search (mutually exclusive with `training`)
  mode: full              # "full" or "per_cwe" ("ovr" exists in the code but only train_moe.py's expert tuning uses it)
  metric: f1              # roc_auc | accuracy | f1 | precision | recall
  n_trials: 100
  save_models: false      # save tuned models alongside results
  search_space:
    rf:
      n_estimators:
        type: range        # [min, max] or [min, max, step] — int or float
        values: [100, 1000, 100]
      max_features:
        type: choice
        values: ["sqrt", "log2"]

save_models: false       # (training mode only) whether to pickle the trained model(s) to output_dir/models
```

Notes:

- **`datasets`** holds 1–2 entries: `load_datasets` reads them in the order they appear and treats the first as "primary" (the dataframe trained/evaluated on) and the second as "secondary" (extra global features, hstacked in alongside the primary features). A single combined dataset only needs one entry, conventionally named `main`.
- The key **`tfidf`** is special-cased: if `"tfidf"` is a key in `datasets`, the script assumes that dataset has a `docs` text column and fits a `TfidfVectorizer` (params under `training.params.tfidf` / `tuning.search_space.tfidf`) at train time, rather than treating it as plain numeric features. Combine it with a `globals` entry to vectorize TF-IDF + concatenate global features at train time (see `experiments/*/tfidf_globals.yml`). For the prebuilt `combined` dataset (TF-IDF already merged in as numeric columns by `build_datasets.py`), use key `main` instead, so no vectorizer is (re)fit.
- `mode: per_cwe` trains one binary one-vs-rest model per CWE found in `filename`; `mode: full` trains a single model evaluated per-CWE and overall.
- Outputs land in `output_dir`: `results.json` (per-CWE metrics), `overall_results.json` (aggregate), and for tuning runs `best_params.json`. Models are only written if `save_models: true` (training) or `tuning.save_models: true` (tuning), to `output_dir/models/`.

## `train_moe.py`

Trains per-CWE expert models, then a meta-model that combines expert predictions (+ raw features) into a single prediction.

```bash
python -m src.training.train_moe --config experiments/moe/combined.yml
```

Config schema differs from the single-model scripts:

```yaml
experiment_name: "moe_combined"
output_dir: artifacts/moe/combined/
datasets:
  main: datasets/processed/unbalanced/combined/dataset.pkl

experts:
  model: lgbm            # rf | xgboost | lgbm — which trainer to reuse per-CWE
  params:
    lgbm: { ... }

meta_model:
  model: logistic_regression   # logistic_regression | random_forest | xgboost
  params:
    logistic_regression: { ... }
```

Or replace `experts`/`meta_model` with `tuning.experts` / `tuning.meta_model` blocks (same `search_space`/`metric`/`n_trials` shape as above) to tune instead of using fixed params — see `experiments/*/tuning/` for worked examples of both.

The dataset is split three ways internally: part for training experts, part for training the meta-model, and a held-out test set. Outputs in `output_dir`: `results.json` (per-CWE meta-model metrics), `overall_results.json`, and `models/` (experts + meta-model, always saved). When the meta-model uses fixed params (i.e. no `tuning.meta_model` block), an extra `permutation_sanity_check.json` is written: the meta-model refit on shuffled labels — should score near chance; a high score signals label leakage in the meta-features.
