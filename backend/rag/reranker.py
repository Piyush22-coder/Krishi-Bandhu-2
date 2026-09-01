"""Multilingual reranker for cross-lingual retrieval quality.

Uses BAAI/bge-reranker-v2-m3 (multilingual cross-encoder, Apache-2.0, non-gated)
lazily loaded via sentence-transformers. Swappable with a lightweight mode.
"""
import os
from typing import List, Dict, Any

RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
RERANKER_MAX_LEN = int(os.environ.get("RERANKER_MAX_LEN", "512"))

_model = None
_model_name = None


def _get_model():
    global _model, _model_name
    if _model is None or _model_name != RERANKER_MODEL:
        from sentence_transformers import CrossEncoder
        print(f"[RERANK] loading {RERANKER_MODEL} ...")
        _model = CrossEncoder(RERANKER_MODEL, max_length=RERANKER_MAX_LEN)
        _model_name = RERANKER_MODEL
        print("[RERANK] loaded.")
    return _model


def _lexical_overlap(query: str, text: str) -> float:
    import re
    q_tokens = set(re.findall(r"[A-Za-z\u0900-\u097F]+", query.lower()))
    if not q_tokens:
        return 0.0
    t_tokens = set(re.findall(r"[A-Za-z\u0900-\u097F]+", text.lower()))
    return len(q_tokens & t_tokens) / len(q_tokens)


def rerank(query: str, chunks: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    mode = os.environ.get("RERANKER", "lexical").lower()
    if mode == "none":
        return chunks[:top_k]

    if mode == "cross":
        try:
            model = _get_model()
            pairs = [(query, c["text"][:RERANKER_MAX_LEN]) for c in chunks]
            scores = model.predict(pairs)
            if isinstance(scores, list) and len(scores) == 1 and isinstance(scores[0], (list, tuple)):
                scores = scores[0]
            for c, s in zip(chunks, scores):
                c["rerank_score"] = float(s)
            chunks.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)
            return chunks[:top_k]
        except Exception as e:
            print(f"[RERANK] cross-encoder failed ({e}); using fusion order.")

    if mode == "auto":
        # Adaptive: run the expensive cross-encoder ONLY when fusion quality is
        # uncertain. A strong, separated top-1 fusion score means BM25+BGE-M3 already
        # agree — the cross-encoder (20-34 s CPU) adds little. When the top candidates
        # are close, the reranker buys real accuracy.
        try:
            import re
            if not chunks:
                return []
            top_rrf = [c.get("rrf", 0.0) for c in chunks[:5]]
            gap = (top_rrf[0] - top_rrf[1]) if len(top_rrf) > 1 else 1.0
            strong = (top_rrf[0] >= float(os.environ.get("RERANK_AUTO_STRONG", "0.03")) and gap >= float(os.environ.get("RERANK_AUTO_GAP", "0.005")))
            if strong:
                print(f"[RERANK] auto: skipping cross-encoder (top1={top_rrf[0]:.4f} gap={gap:.4f})")
                for c in chunks:
                    c["rerank_score"] = c.get("rrf", 0.0)
                chunks.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)
                return chunks[:top_k]
            print(f"[RERANK] auto: running cross-encoder (top1={top_rrf[0]:.4f} gap={gap:.4f})")
            model = _get_model()
            pairs = [(query, c["text"][:RERANKER_MAX_LEN]) for c in chunks]
            scores = model.predict(pairs)
            if isinstance(scores, list) and len(scores) == 1 and isinstance(scores[0], (list, tuple)):
                scores = scores[0]
            for c, s in zip(chunks, scores):
                c["rerank_score"] = float(s)
            chunks.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)
            return chunks[:top_k]
        except Exception as e:
            print(f"[RERANK] auto failed ({e}); using fusion order.")

    # Lightweight lexical-overlap fallback over fusion score.
    for c in chunks:
        overlap = _lexical_overlap(query, c["text"])
        c["rerank_score"] = 0.6 * c.get("rrf", 0.0) + 0.4 * overlap
    chunks.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)
    return chunks[:top_k]