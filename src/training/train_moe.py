import argparse
import optuna
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import yaml
from pathlib import Path
from typing import Callable, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
import scipy
from training.utils import (
    load_datasets,
    run_tuning,
    split_data,
    suggest_param,
    train_eval_ovr,
    save_models,
    save_results,
    validate_data,
    handle_na,
)
from training.train_tfidf import transform_tfidf
import training.train_rf as train_rf
import training.train_xgboost as train_xgboost
import training.train_lgbm as train_lgbm
from scipy.sparse import csr_matrix, hstack, issparse
from data.utils.utils import train_test_split
from utils.seed import set_seed

SEED = 42


def _unwrap_estimator(expert):
    """
    expert can be:
      - sklearn estimator with predict_proba
      - dict like {"rf_model": est, "tfidf_vectorizer": vec, ...}
      - dict like {"lgbm_model": est, ...}, {"xgb_model": est, ...}
    Returns: (estimator, extras_dict)
    """
    if hasattr(expert, "predict_proba"):
        return expert, {}

    if isinstance(expert, dict):
        # Try common keys first
        for k in ("rf_model", "lgbm_model", "xgboost_model", "model", "clf"):
            if k in expert and hasattr(expert[k], "predict_proba"):
                return expert[k], expert

        # Fallback: find any value that looks like an estimator
        for v in expert.values():
            if hasattr(v, "predict_proba"):
                return v, expert

    raise TypeError(f"Unsupported expert type: {type(expert)}")


def predict_expert_proba(expert, X, X_globals=None):
    """
    Works for:
      - plain estimators: expert.predict_proba(...)
      - TF-IDF bundles: {"*_model": est, "tfidf_vectorizer": vec}
    """
    est, extras = _unwrap_estimator(expert)

    # --- Build the exact feature matrix expected by the estimator ---
    if isinstance(extras, dict) and "tfidf_vectorizer" in extras:
        vec = extras["tfidf_vectorizer"]
        X_feat = transform_tfidf(vec, X["docs"])
    else:
        X_feat = handle_na(X)

    if X_globals is not None:
        X_globals = handle_na(X_globals)
        X_feat = hstack([X_feat, X_globals]) if scipy.sparse.issparse(X_feat) else hstack([scipy.sparse.csr_matrix(X_feat.values), X_globals])

    return est.predict_proba(X_feat)[:, 1]


def build_raw_feature_matrix(df, globals_df=None, expert_models=None):
    """
    Build raw feature matrix for meta-model.

    Priority:
      1) TF-IDF (if present)
      2) Local numeric features from df
      3) Optional global features

    Returns:
      X_raw: 2-D matrix (csr_matrix or np.ndarray)
    """

    if "docs" not in df.columns:
        X_local = df.drop(
            columns=["filename", "label", "id", "split"],
            errors="ignore",
        )
        validate_data(X_local)
    else:
        X_local = None

    X_text = None
    if "docs" in df.columns and expert_models is not None:
        for expert in expert_models.values():
            if isinstance(expert, dict) and "tfidf_vectorizer" in expert:
                vec = expert["tfidf_vectorizer"]
                from training.train_tfidf import transform_tfidf
                X_text = transform_tfidf(vec, df["docs"])  # sparse
                break

    X_globals = None
    if globals_df is not None:
        ids = df["id"].values
        X_globals = (
            globals_df
            .set_index("id")
            .drop(columns=["filename", "label", "split", "id"], errors="ignore")
            .values
        )

    blocks = []

    if X_text is not None:
        blocks.append(X_text)

    if X_local is not None and X_local.shape[1] > 0:
        blocks.append(csr_matrix(X_local))         # convert dense to sparse

    if X_globals is not None and X_globals.shape[1] > 0:
        blocks.append(csr_matrix(X_globals))       

    if not blocks:
        raise ValueError("No raw features available to stack")

    if len(blocks) == 1:
        return blocks[0]

    return hstack(blocks, format="csr")


def build_meta_features(
    expert_models: Dict[str, Any],
    df: pd.DataFrame,
    globals_df: Optional[pd.DataFrame] = None,
    stack_X: bool = True,
):
    """
    Build meta-features with shape:
      (n_samples, n_experts)

    Each expert predicts on ALL samples.
    """

    # --- Prepare base X once ---
    y = df["label"].values
    ids = df["id"].values

    X = df.drop(columns=["filename", "label", "id", "split"], errors="ignore")
    validate_data(X)
    n_samples = len(df)
    cwe_names = list(expert_models.keys())
    n_experts = len(cwe_names)
    X_meta = csr_matrix((n_samples, n_experts), dtype=np.float32)

    if globals_df is not None:
        X_globals = globals_df.set_index("id").loc[ids].drop(
            columns=["filename", "label", "split", "id"], errors="ignore"
        )
        validate_data(X_globals)
    else:
        X_globals = None

    # --- Each expert predicts on ALL rows ---
    for j, (cwe, expert) in enumerate(expert_models.items()):
        probs = predict_expert_proba(expert, X, X_globals)
        assert len(probs) == len(df), f"Expert {cwe} returned wrong size"
        X_meta[:, j] = probs
    # Stack raw X ONCE
    if stack_X:
        X_raw = build_raw_feature_matrix(
            df,
            globals_df=globals_df,
            expert_models=expert_models,
        )
        X_meta = hstack([X_meta, X_raw], format="csr")
        return X_meta, y, cwe_names

    return X_meta, y, cwe_names


def eval_moe(y_true, y_prob):
    y_pred = (y_prob > 0.5).astype(int)
    return {
        "support": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0.0),
        "recall": recall_score(y_true, y_pred, zero_division=0.0),
        "f1": f1_score(y_true, y_pred, zero_division=0.0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
        "false_positive_rate": np.sum((y_pred == 1) & (y_true == 0)) / np.sum(y_true == 0) if np.sum(y_true == 0) > 0 else 0.0,
        "false_negative_rate": np.sum((y_pred == 0) & (y_true == 1)) / np.sum(y_true == 1) if np.sum(y_true == 1) > 0 else 0.0
    }


def eval_moe_per_cwe(
    df_test: pd.DataFrame,
    y_prob: np.ndarray,
):
    """
    Evaluate MoE per CWE.
    Assumes y_prob is aligned row-wise with df_test.
    """
    results = {}

    # Ensure alignment
    assert len(df_test) == len(y_prob)

    for cwe, group in df_test.groupby("filename"):
        mask = (df_test["filename"] == cwe).values

        y_true = df_test.loc[mask, "label"].values
        y_p = y_prob[mask]

        # Skip CWEs with only one class
        if len(np.unique(y_true)) < 2:
            continue

        y_pred = (y_p > 0.5).astype(int)

        results[cwe] = {
            "support": int(len(y_true)),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0.0),
            "recall": recall_score(y_true, y_pred, zero_division=0.0),
            "f1": f1_score(y_true, y_pred, zero_division=0.0),
            "roc_auc": roc_auc_score(y_true, y_p) if len(np.unique(y_true)) > 1 else 0.0,
            "false_positive_rate": np.sum((y_pred == 1) & (y_true == 0)) / np.sum(y_true == 0) if np.sum(y_true == 0) > 0 else 0.0,
            "false_negative_rate": np.sum((y_pred == 0) & (y_true == 1)) / np.sum(y_true == 1) if np.sum(y_true == 1) > 0 else 0.0
        }

    return results


def tune_meta_model(
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        expert_models: Dict[str, Any],
        model_type: str,
        metric: str,
        n_trials: int,
        search_space: Dict[str, Any],
        **kwargs: Any
) -> Dict[str, Any]:
    train_globals, val_globals, test_globals = kwargs.get("globals", (None, None, None))

    X_meta_train, y_train, _ = build_meta_features(expert_models, train, globals_df=train_globals)
    X_meta_val, y_val, _ = build_meta_features(expert_models, val, globals_df=val_globals)
    X_meta_test, y_test, _ = build_meta_features(expert_models, test, globals_df=test_globals)

    def objective(trial):
        model = select_meta_model(model_type)(params = {
            model: {param_key: suggest_param(trial, f"{model}_{param_key}", param_values) for param_key, param_values in params.items()}
            for model, params in search_space.items()
        })

        model.fit(X_meta_train, y_train)
        y_prob = model.predict_proba(X_meta_val)[:, 1]
        return eval_moe(y_val, y_prob)[metric]

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(sampler=sampler, direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    model = select_meta_model(model_type)(**study.best_params)
    model.fit(X_meta_train, y_train)
    y_prob = model.predict_proba(X_meta_test)[:, 1]

    return eval_moe(y_test, y_prob), study.best_params, model

def select_meta_model(model: str):
    match model:
        case "logistic_regression":
            return LogisticRegression
        case "random_forest":
            return RandomForestClassifier
        case "xgboost":
            return XGBClassifier
        case _:
            raise ValueError(f"Unsupported meta-model: {model}")


def select_model_trainer(model: str, mode: str, use_tfidf: bool = False):
    match model:
        case "rf":
            select_functions = train_rf.select_functions
        case "xgboost":
            select_functions = train_xgboost.select_functions
        case "lgbm":
            select_functions = train_lgbm.select_functions
        case _:
            raise ValueError(f"Unsupported expert model: {model}")

    return select_functions(mode=mode, use_tfidf=use_tfidf)

def main(config: Dict):
    set_seed(SEED)

    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    primary, secondary = load_datasets(config["datasets"])
    train_experts, train_meta, test = split_data(primary, separate_val=True)

    # We use the train split (0.4) for training the experts
    # We split the train_experts portion into train and val
    train_experts = train_test_split(train_experts, test_size=0.2, random_state=SEED)
    train_meta = train_test_split(train_meta, test_size=0.1, random_state=SEED)

    train_experts_globals, train_meta_globals, test_globals = (
        split_data(secondary, separate_val=True)
        if secondary is not None
        else (None, None, None)
    )

    #--------------------------------------------------------
    # Train/tune experts
    #--------------------------------------------------------

    train_expert, _, val_expert = split_data(train_experts, separate_val=False)
    train_ids = train_expert["id"].values
    val_ids = val_expert["id"].values
    train_globals_expert = train_experts_globals[train_experts_globals["id"].isin(train_ids)] if train_experts_globals is not None else None
    val_globals_expert = train_experts_globals[train_experts_globals["id"].isin(val_ids)] if train_experts_globals is not None else None

    if "tuning" in config:
        model = config["tuning"]["experts"]["model"]
        train_func, _ = select_model_trainer(model, mode="per_cwe", use_tfidf=("tfidf" in config["datasets"]))
        logger.info("Tuning experts hyperparameters...")
    

        _, best_params, expert_models = run_tuning(
            tuning_config=config["tuning"]["experts"],
            train_func=train_func,
            train=train_expert,
            val=val_expert,
            test=test,
            globals=(train_globals_expert, val_globals_expert, test_globals),
            out_dir=Path(config.get("output_dir", "output")),
            return_results=True,
        )
    else:
        logger.info("Training CWE experts...")
        model = config["experts"]["model"]
        train_func, _ = select_model_trainer(model, mode="per_cwe", use_tfidf=("tfidf" in config["datasets"]))
        _, expert_models = train_eval_ovr(
            train=train_expert,
            val=val_expert,
            test=test,
            train_func=train_func,
            globals=(train_globals_expert, val_globals_expert, test_globals),
            params=config["experts"]["params"],
            use_tqdm=True,
        )

    # --------------------------------------------------------
    # Train/tune meta-model
    # --------------------------------------------------------

    logger.info("Building meta-features...")

    train_meta, _, val_meta = split_data(train_meta, separate_val=False)
    train_ids = train_meta["id"].values
    val_ids = val_meta["id"].values
    train_globals_meta = train_meta_globals[train_meta_globals["id"].isin(train_ids)] if train_meta_globals is not None else None
    val_globals_meta = train_meta_globals[train_meta_globals["id"].isin(val_ids)] if train_meta_globals is not None else None


    if "tuning" in config and "meta_model" in config["tuning"]:

        logger.info("Tuning meta-model hyperparameters...")

        model_type = config["tuning"]["meta_model"].get("model", "logistic_regression")
        results, best_meta_params, meta_model = tune_meta_model(
            train=train_meta,
            val=val_meta,
            test=test,
            expert_models=expert_models,
            model_type=model_type,
            metric=config["tuning"]["meta_model"].get("metric", "f1"),
            n_trials=config["tuning"]["meta_model"].get("n_trials", 20),
            search_space=config["tuning"]["meta_model"].get("search_space", {}),
            globals=(train_globals_meta, val_globals_meta, test_globals)
        )
        logger.info(f"Best meta-model params: {best_meta_params}")
        save_results(best_meta_params, out_dir, "best_meta_params.json")


    else:
        X_meta_train, y_train, _ = build_meta_features(
            expert_models, train_meta, globals_df=train_globals_meta
        )
        logger.info("Training meta-model...")
        model_type = config["meta_model"].get("model", "logistic_regression")
        params = config["meta_model"].get("params", {})
        params = params.get(model_type, params)
        meta_model = select_meta_model(model_type)(**params)
        meta_model.fit(X_meta_train, y_train)

        X_meta_val, y_val, _ = build_meta_features(
            expert_models, val_meta, globals_df=val_globals_meta
        )
        prob_val = meta_model.predict_proba(X_meta_val)[:, 1]
        val_results = eval_moe(y_val, prob_val)
        logger.info(f"Meta-model validation results: {val_results}")


    # Test the meta-model on the held-out test set
    X_meta_test, y_test, _ = build_meta_features(
        expert_models, test, test_globals
    )

    y_prob = meta_model.predict_proba(X_meta_test)[:, 1]

    results = eval_moe(y_test, y_prob)
    logger.success(f"MoE results: {results}")
    per_cwe_results = eval_moe_per_cwe(test, y_prob)

    save_results(results, out_dir, "overall_results.json")
    save_results(per_cwe_results, out_dir, "results.json")
    save_models(
        {"experts": expert_models, "meta_model": meta_model},
        out_dir,
    )


    # --------------------------------------------------------
    # Sanity check: a meta-model fit on permuted (shuffled) labels
    # should score at chance level on the held-out test set. If it
    # scores well above chance instead, the meta-features are
    # leaking label information rather than learning real signal.
    # Only meaningful for the (currently only used) non-tuned
    # meta-model path, where model_type/params/X_meta_val/y_val
    # are defined.
    # --------------------------------------------------------
    if not ("tuning" in config and "meta_model" in config["tuning"]):
        y_val_perm = np.random.permutation(y_val)
        perm_model = select_meta_model(model_type)(**params)
        perm_model.fit(X_meta_val, y_val_perm)
        perm_results = eval_moe(y_test, perm_model.predict_proba(X_meta_test)[:, 1])
        logger.info(f"Permutation sanity check (should be near chance level): {perm_results}")
        save_results(perm_results, out_dir, "permutation_sanity_check.json")

    # Save expert trust
    # import pandas as pd
    # weights = pd.Series(meta_model.coef_[0], index=cwe_names)
    # weights.sort_values(ascending=False).to_csv(out_dir / "expert_weights.csv")

    logger.success("MoE training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    main(config)
