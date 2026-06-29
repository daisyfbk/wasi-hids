import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from loguru import logger
from tqdm import tqdm

from data.serializers import save_model

META_COLUMNS = ["filename", "label", "id", "split"]


def suggest_param(trial, name, param):
    type_ = param["type"]
    match type_:
        case "range":
            values = param["values"]
            if len(values) > 3:
                raise ValueError(f"Range type must have at most three values (min, max, step), got {values}")
            if all(isinstance(v, int) for v in values):
                step = values[2] if len(values) == 3 else 1
                return trial.suggest_int(name, values[0], values[1], step=step, log=param.get("log", False))
            if all(isinstance(v, float) for v in values):
                return trial.suggest_float(name, values[0], values[1], log=param.get("log", False))
            raise ValueError(f"Range values must be all int or all float, got {values}")
        case "choice":
            return trial.suggest_categorical(name, param["values"])


def parse_best_params(best_params: Dict) -> Dict[str, Dict]:
    """Parse a flat {model_param: value} dict into {model: {param: value}}."""
    parsed: Dict[str, Dict] = {}
    for key, value in best_params.items():
        model_name, param_name = key.split("_", 1)
        parsed.setdefault(model_name, {})[param_name] = value
    return parsed


def train_eval_ovr(
    train: pd.DataFrame,
    val: Optional[pd.DataFrame],
    test: pd.DataFrame,
    train_func: Callable,
    use_tqdm: bool = False,
    **kwargs,
):
    """
    Train one-vs-rest CWE experts.
    Each expert learns: P(CWE_i | X)
    """
    results = {}
    models = {}

    cwe_list = train["filename"].unique()
    train_globals, val_globals, test_globals = kwargs.pop("globals", (None, None, None))
    params = kwargs.pop("params", {})

    # Feature matrices don't depend on the CWE being scored, only the labels do.
    X_train = train.drop(columns=META_COLUMNS, errors="ignore")
    X_test = test.drop(columns=META_COLUMNS, errors="ignore")
    X_val = val.drop(columns=META_COLUMNS, errors="ignore") if val is not None else None

    if train_globals is not None:
        kwargs["X_train_globals"] = train_globals.drop(columns=META_COLUMNS, errors="ignore")
        kwargs["X_test_globals"] = test_globals.drop(columns=META_COLUMNS, errors="ignore")
        kwargs["X_val_globals"] = val_globals.drop(columns=META_COLUMNS, errors="ignore") if val is not None else None
    else:
        kwargs["X_train_globals"] = None
        kwargs["X_test_globals"] = None
        kwargs["X_val_globals"] = None

    progress = tqdm(cwe_list, desc="Training OvR CWE experts") if use_tqdm else cwe_list

    for cwe in progress:
        y_train = (train["filename"] == cwe).astype(int)
        y_test = (test["filename"] == cwe).astype(int)
        if val is not None:
            y_val = (val["filename"] == cwe).astype(int)
            kwargs["val"] = (X_val, y_val)
        else:
            kwargs["val"] = (None, None)

        assert len(X_train) == len(y_train), f"Mismatch in X_train and y_train lengths for CWE {cwe}, got {len(X_train)} and {len(y_train)}"
        assert len(X_test) == len(y_test), f"Mismatch in X_test and y_test lengths for CWE {cwe}, got {len(X_test)} and {len(y_test)}"
        assert kwargs["X_train_globals"] is None or len(kwargs["X_train_globals"]) == len(X_train), f"Mismatch in X_train and X_train_globals lengths for {cwe}, got {len(X_train)} and {len(kwargs['X_train_globals'])}"
        assert kwargs["X_test_globals"] is None or len(kwargs["X_test_globals"]) == len(X_test), f"Mismatch in X_test and X_test_globals lengths for {cwe}, got {len(X_test)} and {len(kwargs['X_test_globals'])}"
        if val is not None:
            assert len(X_val) == len(y_val), f"Mismatch in X_val and y_val lengths for CWE {cwe}, got {len(X_val)} and {len(y_val)}"
            assert kwargs["X_val_globals"] is None or len(kwargs["X_val_globals"]) == len(X_val), f"Mismatch in X_val and X_val_globals lengths for {cwe}, got {len(X_val)} and {len(kwargs['X_val_globals'])}"

        result, model = train_func(
            X_train,
            y_train,
            X_test,
            y_test,
            params=params,
            **kwargs,
        )
        models[cwe] = model
        results[cwe] = result

    return results, models


def train_ovr(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_func: Callable,
    **kwargs,
):
    """Train one-vs-rest CWE experts and return models."""
    cwe_list = train["filename"].unique()
    models = {}
    results = {}

    train_globals, val_globals, _ = kwargs.pop("globals", (None, None, None))

    X_train = train.drop(columns=META_COLUMNS, errors="ignore")
    X_val = val.drop(columns=META_COLUMNS, errors="ignore")

    if train_globals is not None and val_globals is not None:
        kwargs["X_train_globals"] = train_globals.set_index("id").loc[train["id"].values].drop(
            columns=META_COLUMNS, errors="ignore"
        )
        kwargs["X_val_globals"] = val_globals.set_index("id").loc[val["id"].values].drop(
            columns=META_COLUMNS, errors="ignore"
        )
        kwargs["X_test_globals"] = kwargs["X_val_globals"]  # X_test is needed so we use val globals for it as well

    for cwe in cwe_list:
        y_train = (train["filename"] == cwe).astype(int)
        y_val = (val["filename"] == cwe).astype(int)
        kwargs["val"] = (X_val, y_val)

        result, model = train_func(
            X_train,
            y_train,
            X_val,
            y_val,
            **kwargs,
        )
        results[cwe] = result
        models[cwe] = model
    return results, models


def eval_ovr(
    models: Dict[str, Any],
    eval_func: Callable,
    test: pd.DataFrame,
    **kwargs: Any,
) -> Dict[str, float]:
    """Evaluate one-vs-rest CWE experts and return results."""
    results = {}
    for cwe, model in models.items():
        test_group = test[test["filename"] == cwe]
        X_test = test_group.drop(columns=META_COLUMNS)
        y_test = test_group["label"]
        y_test_binary = (y_test == cwe).astype(int)
        results[cwe] = eval_func(model, X_test, y_test_binary, **kwargs)
    return results


def train_eval_for_cwe(
    train: pd.DataFrame,
    val: Optional[pd.DataFrame],
    test: pd.DataFrame,
    train_func: Callable,
    use_tqdm: bool = False,
    **kwargs: Any,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    results = {}
    models = {}
    train_globals, val_globals, test_globals = kwargs.pop("globals", (None, None, None))
    params = kwargs.pop("params", {})

    progress_bar = tqdm(train.groupby("filename"), desc="Training per CWE") if use_tqdm else train.groupby("filename")
    for cwe, group in progress_bar:
        train_ids = group["id"].values
        X_train = group.drop(columns=META_COLUMNS)
        y_train = group["label"]

        if val is not None:
            val_group = val[val["filename"] == cwe]
            val_ids = val_group["id"].values
            X_val = val_group.drop(columns=META_COLUMNS)
            y_val = val_group["label"]
            kwargs["val"] = (X_val, y_val)

        test_group = test[test["filename"] == cwe]
        test_ids = test_group["id"].values
        X_test = test_group.drop(columns=META_COLUMNS)
        y_test = test_group["label"]

        if train_globals is not None and val_globals is not None:
            kwargs["X_train_globals"] = train_globals[train_globals["id"].isin(train_ids)].drop(columns=META_COLUMNS)
            kwargs["X_val_globals"] = val_globals[val_globals["id"].isin(val_ids)].drop(columns=META_COLUMNS) if val is not None else None
            kwargs["X_test_globals"] = test_globals[test_globals["id"].isin(test_ids)].drop(columns=META_COLUMNS)

        result, model = train_func(
            X_train,
            y_train,
            X_test,
            y_test,
            params=params,
            **kwargs,
        )
        models[cwe] = model
        results[cwe] = result
    return results, models


def train_eval_full(
    train: pd.DataFrame,
    val: Optional[pd.DataFrame],
    test: pd.DataFrame,
    train_func: Callable,
    eval_func: Callable,
    use_tqdm: bool = False,
    **kwargs: Any,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    train_ids = train["id"].values
    X_train = train.drop(columns=META_COLUMNS)
    y_train = train["label"]

    X_train_globals, X_val_globals, X_test_globals = kwargs.pop("globals", (None, None, None))

    assert len(y_train) == len(X_train), f"Mismatch in X_train and y_train lengths., got {len(X_train)} and {len(y_train)}"

    if X_train_globals is not None:
        kwargs["X_train_globals"] = X_train_globals[X_train_globals["id"].isin(train_ids)].drop(columns=META_COLUMNS)

    if val is not None:
        X_val = val.drop(columns=META_COLUMNS)
        y_val = val["label"]
        assert len(y_val) == len(X_val), f"Mismatch in X_val and y_val lengths., got {len(X_val)} and {len(y_val)}"
        if X_val_globals is not None:
            X_val_globals = X_val_globals[X_val_globals["id"].isin(val["id"].values)].drop(columns=META_COLUMNS)
            kwargs["eval_set"] = [(X_val, y_val, X_val_globals)]
        else:
            kwargs["eval_set"] = [(X_val, y_val, None)]

    model = train_func(
        X_train,
        y_train,
        params=kwargs.pop("params", {}),
        **kwargs,
    )

    results = {}
    progress_bar = tqdm(test.groupby("filename"), desc="Evaluating on CWEs") if use_tqdm else test.groupby("filename")
    for cwe, group in progress_bar:
        test_ids = group["id"].values
        X_test = group.drop(columns=META_COLUMNS)
        y_test = group["label"]

        if X_test_globals is not None:
            kwargs["X_test_globals"] = X_test_globals[X_test_globals["id"].isin(test_ids)].drop(columns=META_COLUMNS)
            assert len(X_test) == len(kwargs["X_test_globals"]), f"Mismatch in X_test and X_test_globals lengths for CWE {cwe}, got {len(X_test)} and {len(kwargs['X_test_globals'])}"

        results[cwe] = eval_func(
            model,
            X_test,
            y_test,
            **kwargs,
        )

    if X_test_globals is not None:
        kwargs["X_test_globals"] = X_test_globals.drop(columns=META_COLUMNS)

    results["overall"] = eval_func(
        model,
        test.drop(columns=META_COLUMNS),
        test["label"],
        **kwargs,
    )

    return results, {"model": model} if not isinstance(model, dict) else model


def train_for_cwe(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_func: Callable,
    use_tqdm: bool = False,
    **kwargs,
):
    results = {}
    models = {}
    train_globals, val_globals = kwargs.pop("globals", (None, None))
    params = kwargs.pop("params", {})

    progress_bar = tqdm(train.groupby("filename"), desc="Training per CWE") if use_tqdm else train.groupby("filename")
    for cwe, group in progress_bar:
        train_ids = group["id"].values
        X_train = group.drop(columns=META_COLUMNS)
        y_train = group["label"]

        val_group = val[val["filename"] == cwe]
        val_ids = val_group["id"].values
        X_val = val_group.drop(columns=META_COLUMNS)
        y_val = val_group["label"]
        kwargs["val"] = (X_val, y_val)

        if train_globals is not None and val_globals is not None:
            kwargs["X_train_globals"] = train_globals[train_globals["id"].isin(train_ids)].drop(columns=META_COLUMNS)
            kwargs["X_val_globals"] = val_globals[val_globals["id"].isin(val_ids)].drop(columns=META_COLUMNS)

        result, model = train_func(
            X_train,
            y_train,
            X_val,
            y_val,
            params=params,
            **kwargs,
        )
        models[cwe] = model
        results[cwe] = result
    return results, models


def train_full(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_func: Callable,
    eval_func: Callable,
    use_tqdm: bool = False,
    **kwargs,
):
    train_ids = train["id"].values
    X_train = train.drop(columns=META_COLUMNS)
    y_train = train["label"]

    train_globals, val_globals, X_test_globals = kwargs.pop("globals", (None, None))

    assert len(y_train) == len(X_train), f"Mismatch in X_train and y_train lengths., got {len(X_train)} and {len(y_train)}"

    if train_globals is not None:
        kwargs["X_train_globals"] = train_globals[train_globals["id"].isin(train_ids)].drop(columns=META_COLUMNS)

    X_val = val.drop(columns=META_COLUMNS)
    y_val = val["label"]
    assert len(y_val) == len(X_val), f"Mismatch in X_val and y_val lengths., got {len(X_val)} and {len(y_val)}"
    if val_globals is not None:
        X_val_globals = val_globals[val_globals["id"].isin(val["id"].values)].drop(columns=META_COLUMNS)
        kwargs["eval_set"] = [(X_val, y_val, X_val_globals)]
    else:
        kwargs["eval_set"] = [(X_val, y_val, None)]

    model = train_func(
        X_train,
        y_train,
        params=kwargs.pop("params", {}),
        **kwargs,
    )

    results = {}
    progress_bar = tqdm(val.groupby("filename"), desc="Evaluating on CWEs") if use_tqdm else val.groupby("filename")
    for cwe, group in progress_bar:
        X_test = group.drop(columns=META_COLUMNS)
        y_test = group["label"]

        if val_globals is not None:
            X_test_ids = group["id"].values
            kwargs["X_test_globals"] = val_globals[val_globals["id"].isin(X_test_ids)].drop(columns=META_COLUMNS)

        results[cwe] = eval_func(
            model,
            X_test,
            y_test,
            **kwargs,
        )

    if val_globals is not None:
        kwargs["X_test_globals"] = val_globals.drop(columns=META_COLUMNS)

    results["overall"] = eval_func(
        model,
        X_val,
        y_val,
        **kwargs,
    )

    return results, {"model": model} if not isinstance(model, dict) else model


def tune_model(
    train_func: Callable,
    search_space: Dict,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    metric: Literal["roc_auc", "accuracy", "f1", "precision", "recall"] = "roc_auc",
    n_trials: int = 50,
    tune_type: Literal["full", "per_cwe", "ovr"] = "full",
    eval_func: Optional[Callable] = None,
    **kwargs: Any,
) -> Tuple[Dict[str, float], Dict[str, Any], Dict[str, Any]]:
    match tune_type:
        case "per_cwe":
            tuning_func, eval_tuning_func = train_for_cwe, train_eval_for_cwe
        case "ovr":
            tuning_func, eval_tuning_func = train_ovr, train_eval_ovr
        case "full":
            tuning_func, eval_tuning_func = train_full, train_eval_full
        case _:
            raise ValueError(f"Invalid tune_type: {tune_type}. Must be one of ['per_cwe', 'ovr', 'full']")

    def objective(trial):
        params = {
            model: {
                param_name: suggest_param(trial, f"{model}_{param_name}", param_spec)
                for param_name, param_spec in model_search_space.items()
            }
            for model, model_search_space in search_space.items()
        }
        results, _ = tuning_func(
            train,
            val,
            train_func,
            eval_func=eval_func,
            params=params,
            **kwargs,
        )

        if tune_type in ("ovr", "per_cwe"):
            counts = val["filename"].value_counts()
            mean_metric = np.average(
                [res[metric] for res in results.values()],
                weights=[counts.get(cwe, 0) for cwe in results],
            )
        else:
            mean_metric = np.mean([res[metric] for res in results.values()])
        return mean_metric

    logger.info(f"Starting hyperparameter tuning: {n_trials} trials for {tune_type} tuning optimizing {metric}.")
    if tune_type == "full" and eval_func is None:
        raise ValueError("eval_func must be provided for full tuning.")

    sampler = optuna.samplers.TPESampler(
        seed=42,
        n_startup_trials=min(10, int(math.floor(n_trials * 0.75))),
    )
    study = optuna.create_study(sampler=sampler, direction="maximize", study_name=kwargs.get("study_name"))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best_params = parse_best_params(study.best_params)

    results, model = eval_tuning_func(
        train,
        val,
        test,
        train_func,
        eval_func=eval_func,
        params=best_params,
        **kwargs,
    )

    logger.success("Hyperparameter tuning completed.")
    return results, best_params, model


def load_datasets(paths: Dict[str, str]) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load up to two pickled datasets from disk."""
    if len(paths) > 2:
        raise ValueError("load_datasets only supports up to two datasets.")

    datasets = [pd.read_pickle(path) for path in paths.values()]
    logger.info(f"Loaded {len(datasets)} datasets from {paths}")
    return tuple(datasets) if len(datasets) == 2 else (datasets[0], None)


def split_data(
    df: Optional[pd.DataFrame], separate_val: bool = False
) -> Optional[Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]]:
    """Split a dataset into train/val/test sets based on its 'split' column."""
    if df is None:
        return None

    if separate_val:
        train = df[df["split"] == "train"]
        val = df[df["split"] == "val"]
        test = df[df["split"] == "test"]
        logger.info(f"Splitted data into {len(train)} train, {len(val)} val and {len(test)} test samples.")
        return train, val, test

    train = df[df["split"].isin(["train", "val"])]
    test = df[df["split"] == "test"]
    logger.info(f"Splitted data into {len(train)} train and {len(test)} test samples.")
    return train, None, test


def save_results(results: Dict, out_dir: Path, filename: str = "results.json") -> None:
    """Save a results dictionary to JSON, splitting out an 'overall' entry if present."""
    out_dir.mkdir(parents=True, exist_ok=True)

    if "overall" in results:
        overall = results.pop("overall")
        with open(out_dir / "overall_results.json", "w") as f:
            json.dump(overall, f, indent=4, allow_nan=True)

    with open(out_dir / filename, "w") as f:
        json.dump(results, f, indent=4, allow_nan=True)


def save_models(models: Dict[str, Any], out_dir: Path) -> None:
    """Save model(s) to disk."""
    if isinstance(models, dict) and all(isinstance(model, dict) for model in models.values()):
        for cwe, model in models.items():
            save_model(model, out_dir / "models" / cwe)
    else:
        save_model(models, out_dir / "models")


def run_tuning(
    tuning_config: Dict,
    train_func: Callable,
    train: pd.DataFrame,
    val: Optional[pd.DataFrame],
    test: pd.DataFrame,
    out_dir: Path,
    **kwargs: Any,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    """Execute hyperparameter tuning using Optuna."""
    n_trials = tuning_config.get("n_trials", 20)
    metric = tuning_config.get("metric", "roc_auc")
    tune_type = tuning_config.get("mode", "full")
    search_space = tuning_config.get("search_space", {})

    results, best_params, models = tune_model(
        train_func=train_func,
        train=train,
        val=val,
        test=test,
        search_space=search_space,
        n_trials=n_trials,
        metric=metric,
        tune_type=tune_type,
        **kwargs,
    )

    save_results(best_params, out_dir, "best_params.json")
    save_results(results, out_dir, "results.json")
    if tuning_config.get("save_models", False):
        save_models(models, out_dir)

    logger.info(f"Tuning results and best parameters saved to {out_dir}")

    if kwargs.get("return_results", False):
        return results, best_params, models


def validate_data(df: pd.DataFrame) -> None:
    """Assert that df doesn't contain any metadata columns."""
    if isinstance(df, pd.DataFrame):
        for col in META_COLUMNS:
            assert col not in df.columns, f"DataFrame should not contain '{col}' column"


def handle_na(X):
    """Fill NaN values with -1.0; returns X unchanged if it doesn't support fillna."""
    try:
        return X.fillna(-1.0)
    except Exception:
        return X


def run_standard_training(
    config: Dict,
    train_func: Callable,
    eval_func: Optional[Callable],
    train: pd.DataFrame,
    val: Optional[pd.DataFrame],
    test: pd.DataFrame,
    **kwargs: Any,
) -> None:
    """Execute standard model training with fixed parameters."""
    params = config.get("training", {}).get("params", {})
    out_dir = Path(config.get("output_dir"))
    train_mode = config.get("training", {}).get("mode", "full")
    training_func = train_eval_for_cwe if train_mode == "per_cwe" else train_eval_full

    logger.info(f"Starting standard training using {train_mode} mode.")
    results, model = training_func(
        train,
        val,
        test,
        train_func,
        eval_func=eval_func,
        params=params,
        use_tqdm=True,
        **kwargs,
    )
    save_results(results, out_dir, "results.json")
    if config.get("save_models", False):
        save_models(model, out_dir)
    logger.info(f"Training completed. Results and model saved to {out_dir}")
