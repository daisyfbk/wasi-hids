import argparse
import yaml
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
from lightgbm import LGBMClassifier
from scipy.sparse import hstack
import pandas as pd
import numpy as np
from typing import Callable, Dict, Any, Literal, Optional, Tuple
from training.train_tfidf import train_tfidf, transform_tfidf
from training.utils import load_datasets, run_standard_training, run_tuning, split_data, validate_data
from loguru import logger


def train_lgbm(
    X_train,
    y_train,
    params: Dict[str, Any] = {},
    **kwargs: Any
):
    validate_data(X_train)

    params = params.get("lgbm", params)
    eval_set = kwargs.get("eval_set", None)
    if eval_set is not None:
        for i, s in enumerate(eval_set):
            if len(s) > 2:
                X_eval, y_eval, _ = s
                eval_set[i] = (X_eval, y_eval)
    model = LGBMClassifier(verbose=-1, **params)
    model.fit(X_train, y_train, feature_name="auto", eval_set=eval_set)
    return model


def eval_lgbm(
    model: LGBMClassifier,
    X_test,
    y_test,
    **kwargs: Any
) -> Dict[str, float]:
    validate_data(X_test)


    val_probs = model.predict_proba(X_test)[:, 1]
    val_preds = model.predict(X_test)
    results = {
        "support": len(y_test),
        "accuracy": accuracy_score(y_test, val_preds),
        "precision": precision_score(y_test, val_preds, zero_division=0.0),
        "recall": recall_score(y_test, val_preds, zero_division=0.0),
        "f1": f1_score(y_test, val_preds, zero_division=0.0),
        "roc_auc": roc_auc_score(y_test, val_probs) if len(np.unique(y_test)) > 1 else 0.0,
        "false_positive_rate": np.sum((val_preds == 1) & (y_test == 0)) / np.sum(y_test == 0) if np.sum(y_test == 0) > 0 else 0.0,
        "false_negative_rate": np.sum((val_preds == 0) & (y_test == 1)) / np.sum(y_test == 1) if np.sum(y_test == 1) > 0 else 0.0
    }
    return results


def train_eval_lgbm(
    X_train,
    y_train,
    X_test,
    y_test,
    params: Dict[str, Any] = {},
    **kwargs: Any
) -> Dict[str, float]:
    X_val, y_val = kwargs.get("val", (None, None))
    validate_data(X_train)
    validate_data(X_test)
    if X_val is not None:
        validate_data(X_val)
    model = train_lgbm(
        X_train,
        y_train,
        params=params.get("lgbm", {}),
        eval_set=[(X_val, y_val)] if X_val is not None and y_val is not None else None,
        )
    results = eval_lgbm(model, X_test, y_test)
    return results, {"lgbm_model": model}


def train_with_tfidf_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Dict[str, Any],
    **kwargs: Any
) -> Dict[str, Any]:
    validate_data(X_train)

    vectorizer, X_train_tfidf = train_tfidf(
        X_train["docs"], params=params.get("tfidf", {})
    )

    if X_train_tfidf.shape[0] != len(y_train):
        X_train_tfidf = X_train_tfidf.T

    if kwargs.get("X_train_globals") is not None:
        assert X_train_tfidf.shape[0] == kwargs["X_train_globals"].shape[0], "Number of samples in TF-IDF features and global features must match"
        X_train_final = hstack([X_train_tfidf, kwargs["X_train_globals"]])
    else:
        X_train_final = X_train_tfidf


    if kwargs.get("eval_set") is not None:
        new_eval_set = []
        for X_eval_df, y_eval, X_eval_globals in kwargs["eval_set"]:
            X_eval_tfidf = transform_tfidf(vectorizer, X_eval_df["docs"])

            if X_eval_tfidf.shape[0] != len(y_eval):
                X_eval_tfidf = X_eval_tfidf.T

            if X_eval_globals is not None:
                validate_data(X_eval_globals)
                X_eval_final = hstack([X_eval_tfidf, X_eval_globals])
            else:
                X_eval_final = X_eval_tfidf
            new_eval_set.append((X_eval_final, y_eval))

        kwargs["eval_set"] = new_eval_set


    lgbm = train_lgbm(
        X_train_final,
        y_train,
        params=params.get("lgbm", {}),
        **kwargs
    )

    return {
        "lgbm_model": lgbm,
        "tfidf_vectorizer": vectorizer
    }


def eval_with_tfidf_features(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    **kwargs: Any
) -> Dict[str, float]:
    validate_data(X_test)
    lgbm, vectorizer= models["lgbm_model"], models["tfidf_vectorizer"]
    X_test = transform_tfidf(vectorizer, X_test["docs"])
    X_test_globals = kwargs.get("X_test_globals", None)

    if X_test_globals is not None:
        X_test = hstack([X_test, X_test_globals])

    results = eval_lgbm(lgbm, X_test, y_test)
    return results


def train_eval_with_tfidf_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: Dict[str, Any],
    **kwargs: Any
) -> Dict[str, float]:
    X_val, y_val = kwargs.get("val", (None, None))
    X_val_globals = kwargs.get("X_val_globals", None)
    validate_data(X_train)
    validate_data(X_test)
    if X_val is not None:
        validate_data(X_val)
        if X_val_globals is not None:
            validate_data(X_val_globals)
            assert X_val.shape[0] == X_val_globals.shape[0], "Number of samples in validation set and validation global features must match"
            kwargs["eval_set"] = [(X_val, y_val, X_val_globals)]

        else:
            kwargs["eval_set"] = [(X_val, y_val, None)]
    else:
        kwargs["eval_set"] = None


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
                logger.info("Using only global features for training and evaluation in full mode.")
                return train_lgbm, eval_lgbm
        case "per_cwe":
            if use_tfidf:
                logger.info("Using TF-IDF features for training and evaluation in per_cwe mode.")
                return train_eval_with_tfidf_features, None
            else:
                logger.info("Using only global features for training and evaluation in per_cwe mode.")
                return train_eval_lgbm, None
        case _:
            raise ValueError(f"Invalid mode: {mode}")


def main(config: Dict) -> None:
    """Main training pipeline for LightGBM classifier."""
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
            globals=(train_globals, val_globals, test_globals),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LightGBM Classifier")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    args = parser.parse_args()

    with open(Path(args.config), "r") as f:
        config = yaml.safe_load(f)

    main(config)
