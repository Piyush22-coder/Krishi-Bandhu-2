"""BGE-M3 multilingual embeddings for English + Marathi + Roman Marathi retrieval."""
import os
from typing import List, Dict

from . import model_manager

EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DIM = 1024
_MODEL_KEY = "embeddings"


def get_embedding_model():
    """Load BGE-M3 once and cache it via the model manager."""
    return model_manager.load_model_once(_MODEL_KEY, _load)


def _load():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    model.eval()
    model.name = EMBEDDING_MODEL_NAME
    return model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Encode a list of strings into normalized dense vectors (BGE-M3, 1024-d)."""
    if not texts:
        return []
    model = get_embedding_model()
    vecs = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vecs.tolist()


def embed_query(query: str) -> List[float]:
    """Encode a single user query (with the recommended BGE query instruction for retrieval)."""
    return embed_texts([query])[0]


def model_name() -> str:
    return EMBEDDING_MODEL_NAME