import argparse
import json
import pickle
from pathlib import Path
from loguru import logger

import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2
from data.utils.utils import train_test_split, clean_filenames, filter_executions
from typing import Any, Dict
from src.data.feature_engineering import build_global_features_dataset, build_flat_seq_plus_globals_dataset, build_docs_dataset, parse_dataset_args_results
from src.training.train_tfidf import train_tfidf, transform_tfidf

def main(args: Dict[str, Any]) -> None:
    logger.info("Building datasets...")
    df = pd.read_pickle(args.input_path)
    logger.success(f"Loaded raw dataset with {len(df.groupby('id'))} executions.")
    df = clean_filenames(df)
    if args.cwe_to_exclude is not None:
        with open(args.cwe_to_exclude, "r") as f:
            cwe_to_exclude = [line.strip() for line in f.readlines()]
    df = filter_executions(df, min_executions=args.min_executions, cwe_to_exclude=cwe_to_exclude if args.cwe_to_exclude is not None else [])
    logger.success(f"Loaded and filtered dataset with {len(df.groupby('id'))} executions.")

    df = train_test_split(
        df,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        max_per_label=args.max_per_label if args.max_per_label > 0 else None,
        )
    logger.success(f"Filtered and split dataset in {1 - args.test_size - args.val_size} train, {args.test_size} test, {args.val_size} val.")

    processed_df = parse_dataset_args_results(df)

    logger.success("Parsed args and results columns.")

    globals_df = build_global_features_dataset(processed_df)

    logger.success("Built global features dataset.")

    docs_df = build_docs_dataset(df, truncate=args.max_len)

    logger.success("Built TF-IDF documents dataset.")

    flat_df = build_flat_seq_plus_globals_dataset(processed_df, globals_df, truncate=args.max_len)
    logger.success("Built flat sequence plus globals dataset.")

    logger.success("Datasets built successfully!")

    datasets = {
        "tfidf": docs_df,
        "flat_seq_plus_globals": flat_df,
        "globals": globals_df,
    }

    if args.tfidf_features:
        tfidf_features_path = Path(args.tfidf_features)
        if not tfidf_features_path.exists():
            logger.error(f"TF-IDF features file {tfidf_features_path} does not exist.")
            return
        with open(tfidf_features_path, "r") as f:
            tfidf_features = json.load(f)

        # Fit the vectorizer on train-split docs only, then transform all
        # splits with it, so val/test vocabulary/IDF never leaks into training.
        train_docs = docs_df.loc[docs_df["split"] == "train", "docs"]
        vectorizer, _ = train_tfidf(train_docs, params=tfidf_features)
        X_tfidf = transform_tfidf(vectorizer, docs_df["docs"])

        if args.tfidf_top_k > 0:
            # Rank n-grams by chi2 against the label using train rows only,
            # then apply the same selection to every split.
            train_mask = (docs_df["split"] == "train").values
            y_train = docs_df.loc[train_mask, "label"].values
            k = min(args.tfidf_top_k, X_tfidf.shape[1])
            selector = SelectKBest(chi2, k=k).fit(X_tfidf[train_mask], y_train)
            X_tfidf = selector.transform(X_tfidf)
            logger.success(f"Selected top {X_tfidf.shape[1]} TF-IDF features via chi2.")

        # Convert X_tfidf to a DataFrame and align it with docs_df's id
        tfidf_col_names = [f"tfidf_{i}" for i in range(X_tfidf.shape[1])]
        tfidf_df = pd.DataFrame(
            X_tfidf.toarray(),
            columns=tfidf_col_names,
        )
        tfidf_df["id"] = docs_df["id"].values  # aligned by position, then used for the merge

        # Merge with flat_df on "id"
        one_df = flat_df.merge(tfidf_df, on="id", how="left")
        logger.success(f"Merged flat_df with TF-IDF features → shape: {flat_df.shape}")
        if args.one_dataset:
            datasets = {
                "combined": one_df,
            }
        else:
            datasets["combined"] = one_df

    for name, dataset in datasets.items():
        output_path = Path(args.output_path)
        out_dir = output_path / name
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_dir / "dataset.pkl", "wb") as f:
            pickle.dump(dataset, f)

        logger.info(f"Saved {name} → {out_dir / 'dataset.pkl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build datasets with execution-level split")

    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--min_executions", type=int, default=0)
    parser.add_argument("--max_len", type=int, default=10)
    parser.add_argument("--max_per_label", type=int, default=0) # 0 means no limit
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size", type=float, default=0.0)
    parser.add_argument("--cwe_to_exclude", type=Path, default=None)
    parser.add_argument("--tfidf-features", type=str, default="", help="path to the TF-IDF features json file (optional)")
    parser.add_argument("--tfidf-top-k", type=int, default=0, help="if > 0, keep only the top-K TF-IDF features ranked by chi2 against the label, fit on the train split (0 means keep all).")
    parser.add_argument("--one-dataset", action="store_true", help="If set, only one dataset will be built and saved to the output path.")

    main(parser.parse_args())
