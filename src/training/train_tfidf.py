from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Dict, Tuple, List, Any
import pandas as pd

def train_tfidf(
        X_train: pd.Series,
        params: Dict[str, Any]={},
) -> Tuple[TfidfVectorizer, Any]:
    """
    Fit a TfidfVectorizer on the training documents and transform them.

    :param X_train: Training documents.
    :type X_train: pd.Series
    :param params: Keyword arguments forwarded to TfidfVectorizer.
    :type params: Dict[str, Any]
    """
    if "min_ngram_range" in params and "max_ngram_range" in params:
        params["ngram_range"] = (params.pop("min_ngram_range"), params.pop("max_ngram_range"))

    if isinstance(params.get("ngram_range"), List):
        params["ngram_range"] = tuple(params["ngram_range"])

    vectorizer = TfidfVectorizer(**params)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    return vectorizer, X_train_tfidf

def transform_tfidf(
        vectorizer: TfidfVectorizer,
        X_data: pd.Series,
) -> Any:
    """
    Transform documents into TF-IDF features using a fitted vectorizer.

    :param vectorizer: Fitted TfidfVectorizer.
    :type vectorizer: TfidfVectorizer
    :param X_data: Documents to transform.
    :type X_data: pd.Series
    """
    X_tfidf = vectorizer.transform(X_data)
    return X_tfidf
