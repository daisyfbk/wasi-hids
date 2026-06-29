import os
import random
import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set random seed for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed.
    deterministic : bool
        Whether to enforce deterministic behavior in PyTorch.
        Set to False if performance is more important than exact reproducibility.
    """

    # Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # Hash-based ops (important for dict / set ordering)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        # PyTorch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    except ImportError:
        pass
