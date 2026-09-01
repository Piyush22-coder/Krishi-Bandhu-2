import os
from typing import List

# Use sentence-transformers for generating 384-d dense embeddings
# Model: BAAI/bge-small-en-v1.5
MODEL_NAME = "BAAI/bge-small-en-v1.5"

_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print(f"Loading embedding model ({MODEL_NAME})...")
            _embedding_model = SentenceTransformer(MODEL_NAME)
        except Exception as e:
            print(f"Warning: Could not load SentenceTransformer ({e}). Falling back to TF-IDF/Hash embeddings.")
            _embedding_model = "FALLBACK"
    return _embedding_model

def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generate dense vector embeddings for a list of text strings.
    """
    model = get_embedding_model()
    if model != "FALLBACK" and model is not None:
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return embeddings.tolist()
    else:
        # Fallback simple feature hashing if sentence-transformers is loading/unavailable locally
        import hashlib
        results = []
        for text in texts:
            vec = [0.0] * 384
            words = text.lower().split()
            for w in words:
                idx = int(hashlib.md5(w.encode()).hexdigest(), 16) % 384
                vec[idx] += 1.0
            norm = sum(x*x for x in vec) ** 0.5 or 1.0
            results.append([x/norm for x in vec])
        return results
