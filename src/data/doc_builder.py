import re
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from data.utils.utils import bucketize_rdt
from data.utils.parsers import ArgumentParser, ResultParser
from data.utils.utils import WASI_CLASSIFICATION


class CanonicalTokenBuilder:

    @staticmethod
    def canon_kv(k: str, v: Any) -> str:
        """Format key-value pair canonically."""
        if isinstance(v, dict) and "kind" in v and "n" in v:
            if v.get("hex") is not None:
                return f"{k}={v['kind']}({v['hex']})"
            return f"{k}={v['kind']}_n={v['n']}"
        if isinstance(v, list):
            return f"{k}_n={len(v)}"
        return f"{k}={v}"

    @staticmethod
    def build_event_token(
        row: Dict[str, Any],
        ptr_map: Dict[str, str],
        *,
        include_ptr_fields: bool = False,
        keep_args: Optional[set] = None,
        keep_result_fields: Optional[set] = None,
        **kwargs: Any
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Build canonical token and features for a single event.

        Returns:
            (token, features) - token for similarity, features for ML
        """

        func = row["function"]
        args_parsed = ArgumentParser.parse(row.get("args", ""), ptr_map=ptr_map)
        res_parsed = ResultParser.parse(row.get("results", ""))

        # Default stable arguments to keep
        if keep_args is None:
            keep_args = {
                "argv", "argv_buf", "fd", "iovs", "iovs_len", "path_len", "dirflags", "oflags", "fdflags",
                "fs_rights_base", "fs_rights_inheriting",
                "offset", "whence", "nsubscriptions", "id", "precision",
                "old_fd", "new_fd", "oldpath_len", "newpath_len", "rval",
            }

        arg_parts: List[str] = []
        for k in sorted(keep_args):
            if k not in args_parsed:
                continue
            v = args_parsed[k]
            if (not include_ptr_fields) and isinstance(v, str) and v.startswith("PTR"):
                continue
            arg_parts.append(CanonicalTokenBuilder.canon_kv(k, v))

        # Default result fields to keep
        if keep_result_fields is None:
            keep_result_fields = {
                "status", "errno", "kind", "value", "fd",
                "fs_filetype", "fs_flags_hex", "rights_base_n", "rights_inheriting_n",
                "filetype", "size", "exit_status", "error_inner", "pr_name_len",
            }

        res_parts: List[str] = []
        for k in sorted(keep_result_fields):
            if k in res_parsed:
                res_parts.append(CanonicalTokenBuilder.canon_kv(k, res_parsed[k]))
            else:
                res_parsed[k] = None

        # Build token
        token = func
        if arg_parts:
            token += "|" + "|".join(arg_parts)
        if res_parts:
            token += "|" + "|".join(res_parts)

        if kwargs.get("include_rdt", False):
            token += f"|rdt={row['rdt_bucket']}"


        return token


class DocBuilder:
    """
    Builds canonical document representations of execution traces.

    Transforms raw execution traces into structured documents suitable for
    similarity detection and machine learning classification tasks.
    """

    def __init__(self):
        pass

    def _canonicalize_one_execution(
        self,
        df_id: pd.DataFrame,
        **kwargs: Any
    ) -> List[str]:
        """Process single execution into tokens and features."""
        df_id = df_id.sort_values("dt")
        ptr_map = {}
        tokens = []

        for _, row in df_id.iterrows():
            tok = CanonicalTokenBuilder.build_event_token(
            row.to_dict(),
            ptr_map,
            **kwargs
            )
            tokens.append(tok)

        return tokens


    def build_docs(
        self,
        df: pd.DataFrame,
        **kwargs: Any
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Build canonical documents per execution for similarity detection.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe with columns: id, function, args, results, dt, rdt
        truncate : int, optional
            Truncate executions to max length
        include_rdt : bool
            Include relative delta time in tokens
        **kwargs
            test_size, random_state for train/test split

        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame]
            (execution_docs, processed_events)
        """

        if kwargs.get("include_rdt", False):
            df = bucketize_rdt(df, base_labels=kwargs.get("rdt_buckets", ["FAST", "MEDIUM", "SLOW"]))

        slice_len = kwargs.get("truncate", None)

        exec_rows = []
        for exec_id, g in df.groupby("id", sort=False):
            events = self._canonicalize_one_execution(g, **kwargs)
            events = events[:slice_len] if slice_len is not None else events
            exec_rows.append({
                "id": exec_id,
                "label": int(g["label"].iloc[0]),
                "filename": g["filename"].iloc[0],
                "events": events,
                "split": g["split"].iloc[0],
                "docs": " ".join(events),
            })


        docs_df = pd.DataFrame(exec_rows)

        return docs_df
