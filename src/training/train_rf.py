import argparse
import scipy
import yaml
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from scipy.sparse import hstack
import pandas as pd
import numpy as np
from typing import Callable, Dict, Any, List, Literal, Optional, Tuple
from training.train_tfidf import train_tfidf, transform_tfidf
from training.utils import run_standard_training, run_tuning, save_results, load_datasets, validate_data, split_data, handle_na
from loguru import logger

def train_rf(
    X_train: pd.DataFrame | scipy.sparse.csr_matrix,
    y_train: pd.Series,
    params: Dict[str, Any] = {},
    **kwargs: Any
):
    validate_data(X_train)

    params = params.get("rf", params)
    model = RandomForestClassifier(**params)
    X_train = handle_na(X_train)
    model.fit(X_train, y_train)
    return model

def eval_rf(
    model: RandomForestClassifier,
    X_test: pd.DataFrame | scipy.sparse.csr_matrix,
    y_test: pd.Series,
    **kwargs: Any
) -> Dict[str, float]:
    validate_data(X_test)

    X_test = handle_na(X_test)
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = model.predict(X_test)
    results = {
        "support": len(y_test),
        "accuracy": accuracy_score(y_test, test_preds),
        "precision": precision_score(y_test, test_preds, zero_division=0.0),
        "recall": recall_score(y_test, test_preds, zero_division=0.0),
        "f1": f1_score(y_test, test_preds, zero_division=0.0),
        "roc_auc": roc_auc_score(y_test, test_probs) if len(np.unique(y_test)) > 1 else 0.0,
        "false_positive_rate": np.sum((test_preds == 1) & (y_test == 0)) / np.sum(y_test == 0) if np.sum(y_test == 0) > 0 else 0.0,
        "false_negative_rate": np.sum((test_preds == 0) & (y_test == 1)) / np.sum(y_test == 1) if np.sum(y_test == 1) > 0 else 0.0
    }
    return results

def train_eval_rf(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: Dict[str, Any] = {},
    **kwargs: Any
) -> Dict[str, float]:
    model = train_rf(X_train, y_train, params=params.get("rf", {}), **kwargs)
    results = eval_rf(model, X_test, y_test, **kwargs)
    return results, {"rf_model": model}

def train_with_tfidf_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Dict[str, Any],
    **kwargs: Any
) -> Dict[str, Any]:

    vectorizer, X_train = train_tfidf(X_train["docs"], params=params.get("tfidf", {}))

    X_train_globals = kwargs.get("X_train_globals", None)
    if X_train_globals is not None:
        validate_data(X_train_globals)
        X_train_globals = handle_na(X_train_globals)
        X_train = hstack([X_train, X_train_globals])
    rf = train_rf(X_train, y_train, params=params.get("rf", {}))
    return {"rf_model": rf, "tfidf_vectorizer": vectorizer}

def eval_with_tfidf_features(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    **kwargs: Any
) -> Dict[str, float]:
    rf, vectorizer = models["rf_model"], models["tfidf_vectorizer"]
    validate_data(X_test)
    X_test = transform_tfidf(vectorizer, X_test["docs"])

    X_test_globals = kwargs.get("X_test_globals", None)
    if X_test_globals is not None:
        validate_data(X_test_globals)
        X_test_globals = handle_na(X_test_globals)
        X_test = hstack([X_test, X_test_globals])

    results = eval_rf(rf, X_test, y_test)
    return results


def train_eval_with_tfidf_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: Dict[str, Any],
    **kwargs: Any
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    validate_data(X_train)
    validate_data(X_test)
    models = train_with_tfidf_features(
        X_train,
        y_train,
        params=params,
        **kwargs
    )
    results = eval_with_tfidf_features(
        models,
        X_test,
        y_test,
        **kwargs
    )
    return results, models

def select_functions(mode: Literal["full", "per_cwe"], use_tfidf:bool) -> Tuple[Callable, Optional[Callable]]:
    match mode:
        case "full":
            if use_tfidf:
                logger.info("Using TF-IDF features for training and evaluation in full mode.")
                return train_with_tfidf_features, eval_with_tfidf_features
            else:
                logger.info("No TF-IDF features for training and evaluation in full mode.")
                return train_rf, eval_rf
        case "per_cwe":
            if use_tfidf:
                logger.info("Using TF-IDF features for training and evaluation in per_cwe mode.")
                return train_eval_with_tfidf_features, None
            else:
                logger.info("No TF-IDF features for training and evaluation in per_cwe mode.")
                return train_eval_rf, None
        case _:
            raise ValueError(f"Invalid mode: {mode}")


def main(config: Dict) -> None:
    """Main training pipeline for Random Forest classifier."""
    exp_name = config["experiment_name"]
    primary, secondary = load_datasets(config["datasets"])
    train, val, test = split_data(primary, separate_val=True)
    train_globals, val_globals, test_globals = split_data(secondary, separate_val=True) if secondary is not None else (None, None, None)

    if "tuning" in config:
        train_func, eval_func = select_functions(config["tuning"].get("mode", "full"), use_tfidf=("tfidf" in config["datasets"]))

        run_tuning(
            tuning_config=config.get("tuning", {}),
            train_func=train_func,
            train=train,
            val=val,
            test=test,
            eval_func=eval_func,
            globals=(train_globals, val_globals, test_globals),
            out_dir=Path(config.get("output_dir", "output"))
            )
    else:
        train_func, eval_func = select_functions(config["training"].get("mode", "full"), use_tfidf=("tfidf" in config["datasets"]))
        run_standard_training(
            config=config,
            train_func=train_func,
            train=train,
            val=val,
            test=test,
            eval_func=eval_func,
            globals=(train_globals, val_globals, test_globals)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Random Forest Classifier")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    args = parser.parse_args()

    with open(Path(args.config), "r") as f:
        config = yaml.safe_load(f)

    main(config)
