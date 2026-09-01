"""Lightweight, memory-efficient embeddings (<20MB RAM) for Render 512MB free tier."""
import os
import re
from typing import List, Dict, Any
import numpy as np

EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "tfidf-multilingual-lite")
EMBEDDING_DIM = 256
_MODEL_KEY = "embeddings"

_vectorizer = None
_corpus_fitted = False

def _clean_tokens(text: str) -> str:
    # Preserve Devanagari and Latin words
    return " ".join(re.findall(r"[A-Za-z0-9\u0900-\u097F]+", text.lower()))

def _get_vectorizer():
    global _vectorizer, _corpus_fitted
    if _vectorizer is None:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            _vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=EMBEDDING_DIM,
                sublinear_tf=True
            )
        except Exception as e:
            print(f"[EMBED] Vectorizer init fallback: {e}")
    return _vectorizer

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Encode a list of strings into normalized vectors."""
    if not texts:
        return []
    
    # Try sentence-transformers if explicitly available and configured
    use_st = os.environ.get("USE_HEAVY_EMBEDDINGS", "false").lower() == "true"
    if use_st:
        try:
            from sentence_transformers import SentenceTransformer
            from . import model_manager
            model = model_manager.load_model_once(_MODEL_KEY, lambda: SentenceTransformer(EMBEDDING_MODEL_NAME))
            vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
            return vecs.tolist()
        except Exception as e:
            print(f"[EMBED] Heavy embeddings unavailable ({e}), using lightweight TF-IDF")

    vec = _get_vectorizer()
    cleaned = [_clean_tokens(t) for t in texts]
    
    global _corpus_fitted
    if not _corpus_fitted or len(texts) > 5:
        matrix = vec.fit_transform(cleaned).toarray()
        _corpus_fitted = True
    else:
        try:
            matrix = vec.transform(cleaned).toarray()
        except Exception:
            matrix = vec.fit_transform(cleaned).toarray()
            _corpus_fitted = True
            
    # L2 normalize
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = matrix / norms
    return normalized.tolist()

def embed_query(query: str) -> List[float]:
    """Encode a single user query."""
    return embed_texts([query])[0]

def model_name() -> str:
    return EMBEDDING_MODEL_NAME
