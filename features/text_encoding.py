import os
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    from sentence_transformers import SentenceTransformer

    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional heavy dependency
    _SENTENCE_TRANSFORMERS_AVAILABLE = False


def _build_text_series(df: pd.DataFrame, text_cols: List[str]) -> pd.Series:
    """
    Concatenate selected Arabic text columns into a single series of strings.
    """
    if not text_cols:
        return pd.Series([], index=df.index, dtype=str)

    filled = df[text_cols].fillna("Unknown_ar").astype(str)
    # Join multiple Arabic columns into a single text per row
    combined = filled.agg(" ".join, axis=1)
    return combined


def encode_arabic_location_features(
    df: pd.DataFrame,
    text_cols: Optional[List[str]] = None,
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    cache_path: str = "data/arabic_embeddings.parquet",
) -> pd.DataFrame:
    """
    Encodes Arabic text columns into numeric features suitable for ML models.

    - Prefers multilingual sentence-transformer embeddings when available.
    - Falls back to a lightweight frequency-based encoding if the transformer
      library is not installed.
    - Caches the resulting embeddings to speed up future runs.
    """
    if text_cols is None:
        text_cols = [c for c in df.columns if c.endswith("_ar")]

    # Nothing to do if there are no Arabic columns
    if not text_cols:
        return pd.DataFrame(index=df.index)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    # Try loading from cache if it matches the current number of rows
    if os.path.exists(cache_path):
        try:
            cached = pd.read_parquet(cache_path)
            if len(cached) == len(df):
                cached.index = df.index
                return cached
        except Exception:
            # Ignore cache issues and recompute
            pass

    text_series = _build_text_series(df, text_cols)

    if _SENTENCE_TRANSFORMERS_AVAILABLE:
        model = SentenceTransformer(model_name)
        # Encode in batches; suppress progress bar for non-interactive runs
        embeddings = model.encode(
            text_series.tolist(),
            batch_size=128,
            show_progress_bar=False,
        )
        emb_df = pd.DataFrame(
            embeddings,
            index=df.index,
        )
        emb_df.columns = [f"arabic_loc_dim_{i}" for i in range(emb_df.shape[1])]
    else:
        # Fallback: frequency-based encoding of combined Arabic text
        value_counts = text_series.value_counts()
        freq = text_series.map(value_counts) / float(len(text_series))
        emb_df = pd.DataFrame(
            {"arabic_loc_freq": freq.astype(float)},
            index=df.index,
        )

    # Best-effort cache; ignore failures to keep pipeline robust
    try:
        emb_df.to_parquet(cache_path, index=True)
    except Exception:
        pass

    return emb_df

