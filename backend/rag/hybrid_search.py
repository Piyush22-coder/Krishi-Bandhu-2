"""Hybrid retrieval: BM25 (exact terms) + BGE-M3 (semantic, multilingual) via ChromaDB.

Fusion uses Reciprocal Rank Fusion (RRF) — robust across heterogeneous score scales.
"""
import glob
import math
import os
import re
from typing import Dict, List, Any, Optional

from models import embeddings
from . import ingest
from . import reranker
from .roman_mr_expand import expand_roman_marathi
from voice.language import detect_language, is_roman_marathi

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")

# Language-independent lightweight stopwords (English + common Marathi)
_STOP = set(
    "a an the is are was were be been being have has had do does did will would could "
    "should shall may might can to of in for on with at by from as into through during "
    "before after above below between out off over under again further then once here "
    "there when where why how what which who whom this that these those it its i me my "
    "we our you your he him his she her they them their and but or nor not so very just "
    "about up down no all each every both few more most other some such only own same "
    "than too any if because until while tell please know want need help"
    " mala kasa karave kay aahe saanga mhanun ya he ti aani kinva mhanje ka kara tar pan "
    "ashi asa jar nahi hota hoti hote kahi kadhi kuthe kontya tyachya tya ha hi ho"
    .split()
)

_TOKEN = re.compile(r"[A-Za-z\u0900-\u097F]+")


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in _STOP]


class BM25:
    """Pure-Python BM25 (Okapi) over the in-memory corpus."""

    def __init__(self):
        self._docs: List[str] = []
        self._tokenized: List[List[str]] = []
        self._df: Dict[str, int] = {}
        self._avgdl = 0.0
        self.k1 = 1.5
        self.b = 0.75

    def fit(self, docs: List[str]):
        self._docs = docs
        self._tokenized = [_tokenize(d) for d in docs]
        self._df = {}
        total = 0
        for toks in self._tokenized:
            total += len(toks)
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1
        self._avgdl = total / max(len(docs), 1)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        if not self._docs:
            return []
        qtoks = _tokenize(query)
        n = len(self._docs)
        scored = []
        for i, toks in enumerate(self._tokenized):
            if not toks:
                continue
            dl = len(toks)
            score = 0.0
            for t in qtoks:
                tf = toks.count(t)
                if tf == 0:
                    continue
                df = self._df.get(t, 0)
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                tf_norm = (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
                score += idf * tf_norm
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class HybridRetriever:
    def __init__(self):
        self._chunks: List[Dict[str, Any]] = []
        self._texts: List[str] = []
        self._bm25 = BM25()
        self._emb_cache: List[List[float]] = []
        self._ready = False
        self._collection = None

    def _ensure_ready(self):
        if self._ready:
            return
        self._chunks = ingest.load_all_chunks()
        self._texts = [c["text"] for c in self._chunks]
        self._bm25.fit(self._texts)
        self._ready = True
        print(f"[RAG] corpus ready: {len(self._chunks)} chunks")

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        try:
            import chromadb
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            self._collection = client.get_collection(ingest.COLLECTION_NAME)
        except Exception as e:
            print(f"[RAG] chroma unavailable: {e}")
            self._collection = False
        return self._collection

    def _semantic_chroma(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        col = self._get_collection()
        if not col or col.count() == 0:
            return []
        qemb = embeddings.embed_query(query)
        res = col.query(query_embeddings=[qemb], n_results=top_k)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        out = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = 1.0 - float(dist) if float(dist) <= 1.0 else float(dist)
            out.append({"text": doc, "metadata": meta, "score": score, "engine": "bge-m3"})
        return out

    def _semantic_local(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if not self._emb_cache:
            self._emb_cache = embeddings.embed_texts(self._texts)
        qemb = embeddings.embed_query(query)
        scored = []
        for c, emb in zip(self._chunks, self._emb_cache):
            sim = sum(a * b for a, b in zip(qemb, emb))
            scored.append({"text": c["text"], "metadata": c["metadata"], "score": sim, "engine": "bge-m3-local"})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        self._ensure_ready()
        try:
            res = self._semantic_chroma(query, top_k)
            if not res and self._collection is False:
                return self._semantic_local(query, top_k)
            return res
        except Exception as e:
            print(f"[RAG] chroma semantic failed, using local: {e}")
            return self._semantic_local(query, top_k)

    def bm25_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        self._ensure_ready()
        res = self._bm25.search(query, top_k)
        out = []
        for idx, score in res:
            c = self._chunks[idx]
            out.append({"text": c["text"], "metadata": c["metadata"], "score": float(score), "engine": "bm25"})
        return out

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        bm25_k: int = 20,
        semantic_k: int = 30,
        semantic_boost: float = 3.0,
    ) -> List[Dict[str, Any]]:
        """Weighted-RRF fusion of BM25 + BGE-M3 results.

        Semantic results are boosted so keyword-noise from BM25 does not
        outrank genuinely relevant multilingual matches.
        """
        # Roman-Marathi queries transliterate Marathi words into Latin script that
        # do not embed near the English/Devanagari KB chunks. Expand the retrieval
        # query with the English equivalents of recognized terms to improve recall.
        detected = detect_language(query)
        retrieval_query = query
        if is_roman_marathi(query):
            retrieval_query = expand_roman_marathi(query)
            if retrieval_query != query:
                print(f"[RAG] roman-mr query expanded -> {retrieval_query}")

        bm25_res = self.bm25_search(retrieval_query, bm25_k)
        sem_res = self.semantic_search(retrieval_query, semantic_k)

        rrf = {}
        k = 60.0
        for rank, item in enumerate(bm25_res):
            key = item["metadata"].get("chunk_id") or item["text"][:80]
            rrf[key] = {"item": item, "score": 1.0 / (k + rank), "bm25": item["score"], "semantic": 0.0}
        for rank, item in enumerate(sem_res):
            key = item["metadata"].get("chunk_id") or item["text"][:80]
            if key in rrf:
                rrf[key]["score"] += semantic_boost / (k + rank)
                rrf[key]["semantic"] = item["score"]
            else:
                rrf[key] = {"item": item, "score": semantic_boost / (k + rank), "bm25": 0.0, "semantic": item["score"]}

        ranked = sorted(rrf.values(), key=lambda v: v["score"], reverse=True)
        # Build a diverse candidate pool for reranking (cap per source)
        candidates = []
        per_source = {}
        for v in ranked:
            src = v["item"]["metadata"].get("source", "")
            if per_source.get(src, 0) >= 3:
                continue
            per_source[src] = per_source.get(src, 0) + 1
            v["item"]["rrf"] = v["score"]
            v["item"]["bm25_score"] = v["bm25"]
            v["item"]["semantic_score"] = v["semantic"]
            candidates.append(v["item"])
            if len(candidates) >= 25:
                break

        # Cross-lingual (Marathi / mixed) queries need the reranker; English
        # fusion alone is fast and already accurate.
        rerank_query = retrieval_query if is_roman_marathi(query) else query
        if detected in ("mr", "mixed"):
            result = reranker.rerank(rerank_query, candidates, top_k)
        else:
            result = []
            per_source = {}
            for v in candidates:
                src = v["metadata"].get("source", "")
                if per_source.get(src, 0) >= 2:
                    continue
                per_source[src] = per_source.get(src, 0) + 1
                result.append(v)
                if len(result) >= top_k:
                    break

        print(f"[RAG] query_language={detected} bm25_candidates={len(bm25_res)} semantic_candidates={len(sem_res)} candidates={len(candidates)} reranked={len(result)}")
        return result


_retriever = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    return get_retriever().hybrid_search(query, top_k=top_k)