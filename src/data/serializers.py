import pickle
from pathlib import Path
from typing import Dict, Any
import joblib
import numpy as np
import os


def load_dataset(dataset_path: str) -> Dict[str, Any]:
    """
    Load a dataset built by build_datasets.py.

    Parameters
    ----------
    dataset_path : str
        Path to dataset directory (e.g. data/processed/rf_globals)

    Returns
    -------
    dataset : dict
        Dictionary with keys:
        - splits: dict with train / val / test
        - meta: dataset metadata
    """

    dataset_path = Path(dataset_path)
    pkl_path = dataset_path / "dataset.pkl" if dataset_path.is_dir() else dataset_path

    if not pkl_path.exists():
        raise FileNotFoundError(f"Dataset not found: {pkl_path}")

    with open(pkl_path, "rb") as f:
        dataset = pickle.load(f)

    # Sanity checks

    if not isinstance(dataset, dict):
        raise ValueError("Dataset pickle must contain a dictionary")

    if "splits" not in dataset:
        raise ValueError("Dataset missing 'splits' key")

    if "meta" not in dataset:
        raise ValueError("Dataset missing 'meta' key")

    for split in ("train", "val", "test"):
        if split not in dataset["splits"]:
            raise ValueError(f"Missing split '{split}' in dataset")

    return dataset["splits"]["train"], dataset["splits"]["val"], dataset["splits"]["test"]

def save_model(model: Dict[str, Any], path: Path) -> None:
    """
    Save a model to disk using joblib.

    Parameters
    ----------
    model : Any
        Model object to save.
    path : Path
        Path to save the model to.
    """
    os.makedirs(path, exist_ok=True)
    for name, model in model.items():
        model_path = path / f"{name}.joblib"
        joblib.dump(model, model_path)


def save_predictions(
    path,
    *,
    y_val,
    val_probs,
    y_test,
    test_probs,
    test_categories,
):
    """
    Save validation and test predictions to a compressed NumPy archive.

    Parameters
    ----------
    path : str or Path
        Output .npz file path.
    y_val : array-like
        Ground truth labels for validation set.
    val_probs : array-like
        Predicted probabilities for validation set.
    y_test : array-like
        Ground truth labels for test set.
    test_probs : array-like
        Predicted probabilities for test set.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        path,
        y_val=np.asarray(y_val),
        val_probs=np.asarray(val_probs),
        y_test=np.asarray(y_test),
        test_probs=np.asarray(test_probs),
        test_categories=test_categories
    )
