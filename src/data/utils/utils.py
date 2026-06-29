import pandas as pd
from typing import Dict, Any, List
import numpy as np

WASI_CLASSIFICATION: Dict[str, str] = {
        'path_link': {
            "danger_class": "A",
            "type": 1
        },
        'path_rename': {
            "danger_class": "A",
            "type": 1
        },
        'path_symlink': {
            "danger_class": "A",
            "type": 1
        },
        'path_unlink_file': {
            "danger_class": "A",
            "type": 1
        },
        'path_remove_directory': {
            "danger_class": "A",
            "type": 1
        },
        'path_filestat_set_times': {
            "danger_class": "A",
            "type": 1
        },
        'args_get': {
            "danger_class": "A",
            "type": 1
        },
        'environ_get': {
            "danger_class": "A",
            "type": 1
        },
        'proc_exit': {
            "danger_class": "A",
            "type": 2
        },
        'fd_fdstat_set_flags': {
            "danger_class": "B",
            "type": 1
        },
        'fd_tell': {
            "danger_class": "B",
            "type": 1
        },
        'fd_seek': {
            "danger_class": "B",
            "type": 1
        },
        'path_create_directory': {
            "danger_class": "B",
            "type": 1
        },
        'fd_pread': {
            "danger_class": "B",
            "type": 1
        },
        'fd_pwrite': {
            "danger_class": "B",
            "type": 1
        },
        'sock_recv': {
            "danger_class": "B",
            "type": 1
        },
        'fd_read': {
            "danger_class": "B",
            "type": 1
        },
        'sock_send': {
            "danger_class": "B",
            "type": 1
        },
        'fd_write': {
            "danger_class": "B",
            "type": 1
        },
        'fd_filestat_get': {
            "danger_class": "B",
            "type": 1
        },
        'fd_advise': {
            "danger_class": "B",
            "type": 2
        },
        'sched_yield': {
            "danger_class": "B",
            "type": 2
        },
        'fd_renumber': {
            "danger_class": "C",
            "type": 1
        },
        'fd_allocate': {
            "danger_class": "C",
            "type": 1
        },
        'path_open': {
            "danger_class": "C",
            "type": 1
        },
        'random_get': {
            "danger_class": "C",
            "type": 1
        },
        'proc_raise': {
            "danger_class": "C",
            "type": 6
        },
        'fd_close': {
            "danger_class": "D",
            "type": 1
        },
        'path_readlink': {
            "danger_class": "D",
            "type": 1
        },
        'path_filestat_get': {
            "danger_class": "D",
            "type": 1
        },
        'args_sizes_get': {
            "danger_class": "D",
            "type": 1
        },
        'environ_sizes_get': {
            "danger_class": "D",
            "type": 1
        },
        'fd_prestat_get': {
            "danger_class": "D",
            "type": 1
        },
        'fd_prestat_dir_name': {
            "danger_class": "D",
            "type": 1
        },
        'fd_readdir': {
            "danger_class": "D",
            "type": 1
        },
        'clock_res_get': {
            "danger_class": "D",
            "type": 5
        },
        'clock_time_get': {
            "danger_class": "D",
            "type": 5
        },
        'poll_oneoff': {
            "danger_class": "D",
            "type": 6
        },
        'sock_shutdown': {
            "danger_class": "D",
            "type": 7
        },
        'fd_filestat_set_times': {
            "danger_class": "D",
            "type": 9
        },
        'fd_datasync': {
            "danger_class": "D",
            "type": 10
        },
        'fd_sync': {
            "danger_class": "D",
            "type": 10
        },
        'fd_fdstat_get': {
            "danger_class": "D",
            "type": 10
        },
    }


def train_test_split(
        df: pd.DataFrame,
        *,
        test_size: float = 0.2,
        val_size: float = 0.0,
        random_state: int = 42,
        max_per_label: int | None = None
    ) -> pd.DataFrame:

    """
    Split the DataFrame into train, test and validation sets at the execution level, ensuring balanced label distribution across each CWE.

    :param df: the input DataFrame containing 'id', 'label', and 'filename' columns
    :type df: pd.DataFrame
    :param test_size: the proportion of the dataset to include in the test split
    :type test_size: float
    :param val_size: the proportion of the dataset to include in the validation split
    :type val_size: float
    :param random_state: the random seed for reproducibility
    :type random_state: int
    :return: DataFrame with an additional 'split' column indicating 'train', 'val', and 'test' rows
    :rtype: DataFrame
    """

    rng = np.random.default_rng(random_state)
    df["split"] = "test"  # default

    train_size = 1.0 - test_size - val_size

    for name, group in df.groupby("filename"):
        # Sorted so the chosen ids only depend on the random_state, not on
        # the row order of the input DataFrame.
        ids0 = np.sort(group.loc[group["label"].eq(0), "id"].unique())
        ids1 = np.sort(group.loc[group["label"].eq(1), "id"].unique())
        if len(ids0) == 0 or len(ids1) == 0:
            continue

        n0_train = max(1, int(round(len(ids0) * train_size)))
        n1_train = max(1, int(round(len(ids1) * train_size)))
        if max_per_label is not None:
            n0_train = min(n0_train, max_per_label)
            n1_train = min(n1_train, max_per_label)

        chosen0 = rng.choice(ids0, size=min(n0_train, len(ids0)), replace=False)
        chosen1 = rng.choice(ids1, size=min(n1_train, len(ids1)), replace=False)
        train_ids = np.concatenate([chosen0, chosen1])
        df.loc[(df["filename"].eq(name)) & (df["id"].isin(train_ids)), "split"] = "train"

        if val_size > 0.0:
            n0_val = max(0, int(round(len(ids0) * val_size)))
            n1_val = max(0, int(round(len(ids1) * val_size)))

            remaining0 = np.sort(np.setdiff1d(ids0, chosen0))
            remaining1 = np.sort(np.setdiff1d(ids1, chosen1))

            val0 = rng.choice(remaining0, size=min(n0_val, len(remaining0)), replace=False)
            val1 = rng.choice(remaining1, size=min(n1_val, len(remaining1)), replace=False)

            val_ids = np.concatenate([val0, val1])
            df.loc[(df["filename"].eq(name)) & (df["id"].isin(val_ids)), "split"] = "val"
    return df


def bucketize_rdt(df: pd.DataFrame, base_labels: List[Any] = ["FAST", "MEDIUM", "SLOW"]) -> pd.DataFrame:
    """
    This function bucketizes the 'rdt' (relative delta time) values in the DataFrame into quantile-based bins
    for each unique function. The bins are determined based on the distribution of 'rdt' values where the label is 0 (non-vulnerable).
    The resulting bucket labels are assigned to a new column 'rdt_bucket' in the DataFrame.

    :param df: Input DataFrame containing 'function', 'rdt', and 'label' columns
    :type df: pd.DataFrame
    :param base_labels: List of labels to use for the buckets (e.g., ["FAST", "MEDIUM", "SLOW", "VSLOW"])
    :type base_labels: List[Any]
    :return: DataFrame with an additional 'rdt_bucket' column
    :rtype: DataFrame
    """
    if "split" not in df.columns:
        raise ValueError("DataFrame must contain a 'split' column indicating 'train' and 'test' rows.")
    train = df[df["split"] == "train"]

    df["rdt_bucket"] = None

    for func_name, g in train.groupby("function"):
        l0 = g[g["label"] == 0]
        mask = df["function"] == func_name


        # Skip if not enough data to compute bins
        if l0.empty or l0["rdt"].nunique() < 2:
            df.loc[mask, "rdt_bucket"] = "UNKNOWN"
            continue

        # Compute quantile-based edges
        _, EDGES = pd.qcut(
            l0["rdt"],
            q=len(base_labels),
            retbins=True,
            duplicates="drop"
        )

        EDGES[0] = -np.inf  # ensure first bin includes all smaller values
        EDGES[-1] = np.inf # ensure last bin includes all larger values
        n_bins = len(EDGES) - 1
        labels = base_labels[:n_bins]

        df.loc[mask, "rdt_bucket"] = pd.cut(
            df.loc[mask, "rdt"],
            bins=EDGES,
            labels=labels,
            include_lowest=True
        )
    return df


def filter_executions(
    df: pd.DataFrame,
    min_executions: int,
    cwe_to_exclude: List[str] = []
) -> pd.DataFrame:
    """
    Filter out executions (by filename) that have fewer than min_executions unique ids.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing a 'filename' and 'id' column.
    min_executions : int
        Minimum number of unique ids required to keep an execution.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe.
    """
    df = df.groupby("filename").filter(lambda x: len(x["label"].unique()) > 1)

    if min_executions <= 0 and not cwe_to_exclude:
        return df

    execution_counts = df.groupby("filename")["id"].nunique()

    mask = (execution_counts >= min_executions) & (~execution_counts.index.isin(cwe_to_exclude))
    valid_filenames = execution_counts[mask].index

    return df[df["filename"].isin(valid_filenames)]

def truncate_executions(
    df: pd.DataFrame,
    max_steps: int
) -> pd.DataFrame:
    """
    Truncate each execution (by id) to a maximum number of steps.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing an 'id' column.
    max_steps : int
        Maximum number of steps per execution.

    Returns
    -------
    pd.DataFrame
        Truncated dataframe.
    """
    return df.groupby("id", as_index=False).head(max_steps)


def drop_useless_columns(
    df: pd.DataFrame,
    label_col: str = "label",
    cols_to_ignore: set = {"id", "label", "filename", "split"},
) -> pd.DataFrame:
    """
    Drops columns that are useless for classification:
    - Columns where every class has <=1 unique value
    - AND missingness is identical across classes

    :param df: Input DataFrame
    :type df: pd.DataFrame
    :param label_col: Name of the label column
    :type label_col: str
    :param cols_to_ignore: Columns to ignore when checking for useless columns
    :type cols_to_ignore: set
    :return: DataFrame with useless columns dropped
    :rtype: pd.DataFrame
    """

    cols_to_drop = []

    for col in df.columns:
        if col in cols_to_ignore or col == label_col:
            continue

        per_class_nunique = (
            df.groupby(label_col)[col]
              .nunique(dropna=True)
        )

        per_class_non_null = (
            df.groupby(label_col)[col]
              .apply(lambda x: x.notna().any())
        )

        # Column is useless if:
        # - Every class has <=1 unique value
        # - AND missingness is identical across classes
        if (per_class_nunique <= 1).all() and per_class_non_null.nunique() == 1:
            cols_to_drop.append(col)

    return df.drop(columns=cols_to_drop)


def clean_filenames(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the 'filename' column by extracting the base filename without path or extension.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing a 'filename' column.

    Returns
    -------
    pd.DataFrame
        Dataframe with cleaned 'filename' column.
    """
    df['filename'] = df['filename'].str.split('.', n=1).str[-1].str.split('__').str[0]
    return df

def factorize_keep_nan(df: pd.DataFrame, cols_to_ignore: set = {"id", "label", "filename", "split"}):
    for col in df.columns:
        if col in cols_to_ignore:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            codes = df[col].astype("category").cat.codes
            df[col] = codes.replace(-1, np.nan)
    return df
