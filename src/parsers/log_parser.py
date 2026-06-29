from pathlib import Path
import pandas as pd
from loguru import logger
from utils.regex import WASI_P2_LOG_PATTERN
import re
from datetime import datetime, timedelta


def parse_timestamp(ts_str):
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


def parse_log_file(file_path, metadata):
    pattern = re.compile(WASI_P2_LOG_PATTERN, re.MULTILINE)

    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.error(f"Error reading log file {file_path}: {e}")
        return pd.DataFrame()

    logger.info(f"Parsing log file: {file_path}")

    pending = None
    entries = []
    first_timestamp = None
    lines = content.splitlines()
    for line in lines:
        match = pattern.match(line)

        if match is None:
            continue

        d = match.groupdict()
        timestamp = parse_timestamp(d["timestamp"])
        if first_timestamp is None:
            first_timestamp = timestamp

        if d["call_result"] is None:
            pending = {
                "dt":        (timestamp - first_timestamp) / timedelta(milliseconds=1),
                "call_ts":   timestamp,
                "module":    d["module"],
                "function":  d["function"],
                "call_args": d["call_args"],
                "lines":     len(lines),
            }
        elif d["call_result"] is not None and pending is not None:
            call_ts = pending.pop("call_ts")
            pending["call_result"] = d["call_result"]
            pending["rtd"] = (timestamp - call_ts) / timedelta(milliseconds=1)
            pending.update(metadata)
            entries.append(pending)
            pending = None

    return pd.DataFrame(entries)


def main():
    parent_dir = Path("../../datasets/dataset-log/wasip2")

    dataframe = pd.DataFrame()
    file_id = 0

    for dir in parent_dir.iterdir():
        logger.info(f"Processing directory: {dir}")
        for file in dir.iterdir():
            if not (file.name.startswith("CWE") and file.name.endswith(".log")):
                continue

            log_name = file.name.split("__")[0]
            metadata = {
                "filename": file.name,
                "cwe_id":   log_name.split("_")[0],
                "weakness": log_name.split("_", 1)[1],
                "label":    dir.name,
                "id":       file_id,
            }
            file_id += 1

            parsed_log = parse_log_file(file, metadata)
            if not parsed_log.empty:
                dataframe = pd.concat([dataframe, parsed_log], ignore_index=True)

    out = Path("../../datasets/pickles/parsed_wasip2_logs.pkl")
    dataframe.to_pickle(out)
    logger.info(f"Saved parsed logs to {out}")


if __name__ == "__main__":
    main()
