import regex as re
import pandas as pd
from typing import Any, List, Tuple

from data.doc_builder import DocBuilder
from data.utils.parsers import ArgumentParser, ResultParser
from data.utils.utils import (
    WASI_CLASSIFICATION,
    bucketize_rdt,
    drop_useless_columns,
    factorize_keep_nan,
    truncate_executions,
)


def classify_function(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify functions into danger classes and types based on predefined mappings.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing a 'function' column.

    Returns
    -------
    pd.DataFrame
        Dataframe with additional 'danger_class' and 'function_type' columns.
    """
    def get_classification(func_name: str) -> Tuple[str, int]:
        classification = WASI_CLASSIFICATION.get(func_name, {"danger_class": "E", "type": 0})
        return classification["danger_class"], classification["type"]

    classifications = df["function"].apply(get_classification)
    df["danger_class"], df["function_type"] = zip(*classifications)
    return df


def process_dataset(
    df: pd.DataFrame,
    max_args: int = 7,
) -> pd.DataFrame:
    """
    Parse and encode argument names and function results.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing columns:
        - args
        - results
        - function
        - filename
        - module (optional)
    max_args : int
        Maximum number of arguments per call.

    Returns
    -------
    pd.DataFrame
        Processed dataframe with encoded arguments and results.
    """

    def parse_arg_names(arg_str: str) -> List[str]:
        if not arg_str:
            return []
        return [
            line.split("=", 1)[-1]
            for line in arg_str.split()
            if "=" in line
        ]

    def parse_results(results: str) -> List[Any]:
        results = results.replace("result=", "")

        pattern = r'^Ok\((?P<val>(?:[^()]++|\((?&val)\))*)\)$'
        ok = re.findall(pattern, results)

        assert len(ok) in (0, 1)

        res = ok[0].strip("()").rsplit(",", 1) if ok else []
        err = 1 if "Err(" in results else 0
        res.append(err)

        return res

    def split_result(r: List[Any]) -> Tuple[Any, Any, Any]:
        res1 = r[0] if len(r) > 1 else 0
        res2 = r[1] if len(r) > 2 else 0
        return r[-1], res1, res2

    df = bucketize_rdt(df)
    df = classify_function(df)

    df["arg_names"] = df["args"].apply(parse_arg_names)

    unique_args = sorted(
        set(name for names in df["arg_names"] for name in names)
    )
    name_to_id = {name: idx for idx, name in enumerate(unique_args)}

    def encode_args(arg_list: List[str]) -> List[int]:
        ids = [name_to_id[name] + 1 for name in arg_list if name in name_to_id]
        ids += [0] * (max_args - len(ids))
        return ids[:max_args]

    arg_ids = pd.DataFrame(
        df["arg_names"].apply(encode_args).tolist(),
        columns=[f"arg_{i}" for i in range(max_args)],
        index=df.index,
    )

    # ---- RESULT PARSING ----
    df["results"] = df["results"].apply(parse_results)
    df["err"], df["res1"], df["res2"] = zip(*df["results"].map(split_result))

    df["res1"] = pd.factorize(df["res1"])[0]
    df["res2"] = pd.factorize(df["res2"])[0]
    if "rdt_bucket" in df.columns:
        df["rdt_bucket"] = pd.factorize(df["rdt_bucket"])[0]
    if "danger_class" in df.columns:
        df["danger_class"] = pd.factorize(df["danger_class"])[0]

    # ---- FUNCTION & FILENAME ENCODING ----
    df["function"] = df["function"].astype("category").cat.codes
    df["filename"] = (
        df["filename"]
        .str.split(".", n=1).str[-1]
        .str.split("__", n=1).str[0]
    )

    # ---- FINAL CLEANUP ----
    drop_cols = ["arg_names", "args", "results"]
    if "module" in df.columns:
        drop_cols.append("module")

    return pd.concat([df.drop(columns=drop_cols), arg_ids], axis=1)


def build_flat_seq_plus_globals_dataset(
    df: pd.DataFrame,
    globals_df: pd.DataFrame,
    truncate: int | None = 30,
) -> pd.DataFrame:
    if truncate:
        df = truncate_executions(df, truncate)

    protected = {"id", "label", "filename", "split"}
    df = factorize_keep_nan(df, cols_to_ignore=protected)
    df["row_in_id"] = df.groupby("id").cumcount()

    # separate per-id constant columns (already in globals_df) from per-step variable columns
    exclude_cols = set(globals_df.columns) | {"row_in_id"}
    variable_cols = [c for c in df.columns if c not in exclude_cols]

    wide = df.pivot(index="id", columns="row_in_id", values=variable_cols)

    # flatten the MultiIndex
    wide.columns = [f"{col}_{i}" for col, i in wide.columns]
    df_final = wide.join(globals_df.set_index("id"), how="left")
    df_final = df_final.loc[:, df_final.nunique(dropna=False) > 1]

    return drop_useless_columns(df_final.reset_index())


def parse_dataset_args_results(df: pd.DataFrame) -> pd.DataFrame:
    assert {"args", "results"}.issubset(df.columns), "DataFrame must contain 'args' and 'results' columns."

    parsed_args = pd.json_normalize(df["args"].apply(ArgumentParser.parse))
    parsed_results = pd.json_normalize(df["results"].apply(ResultParser.parse))
    df = df.join(parsed_args, rsuffix="_args").join(parsed_results, rsuffix="_results")
    df = df.drop(columns=["args", "results", "module"])
    return drop_useless_columns(df)


def build_global_features_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {
        "id", "label", "filename", "split", "function", "errno",
        "rdt", "dt", "status", "fd", "offset", "error_inner",
    }
    assert required_cols <= set(df.columns), "DataFrame must contain required columns."

    try:
        grouped = df.groupby("id")

        n_steps = grouped.size()
        num_errors = grouped["errno"].sum()
        max_size = grouped["size"].max() if "size" in df.columns else pd.Series(0, index=n_steps.index)

        global_df = pd.DataFrame({
            "id": n_steps.index,
            "label": grouped["label"].first(),
            "filename": grouped["filename"].first(),
            "split": grouped["split"].first(),
            "num_steps": n_steps,
            "num_errors": num_errors,
            "error_ratio": num_errors / n_steps,
            "rdt_median": grouped["rdt"].median(),
            "rdt_std": grouped["rdt"].std().fillna(0),
            "rdt_max": grouped["rdt"].max(),
            "unique_functions": grouped["function"].nunique(),
            "dt_max": grouped["dt"].max(),
            "status_counts": grouped["status"].nunique(),
            "unique_fd": grouped["fd"].nunique(),
            "max_size": max_size,
            "max_offset": grouped["offset"].max(),
        })

        function_counts = pd.crosstab(df["id"], df["function"]).add_suffix("_count")
        error_counts = pd.crosstab(df["id"], df["error_inner"]).add_prefix("error_type_")
        global_df = global_df.join(function_counts).join(error_counts)
    except Exception as e:
        raise RuntimeError(f"The dataset should be preprocessed to include parsed arguments and results. Error: {e}")

    return drop_useless_columns(global_df.reset_index(drop=True))


def build_docs_dataset(
    df: pd.DataFrame,
    truncate: int | None = 30,
    bucketize_rdt: bool = True,
) -> pd.DataFrame:
    doc_df = DocBuilder().build_docs(
        df,
        truncate=truncate,
        include_rdt=bucketize_rdt,
    )
    return doc_df.reset_index()
