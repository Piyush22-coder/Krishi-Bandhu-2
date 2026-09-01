"""Document ingestion: data/*.txt -> chunks -> BGE-M3 embeddings -> ChromaDB.

Preserves source filenames, topic metadata, and chunk ids.
"""
import glob
import os
import re
from typing import List, Dict, Any

from models import embeddings

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
COLLECTION_NAME = "onion_knowledge_bge_m3"

_SEP = re.compile(r"={5,}")
_META = re.compile(r"^(CATEGORY|TITLE|KEYWORDS|SECTION|HEADING|FILE|DOCUMENT):.*$", re.MULTILINE | re.IGNORECASE)


def topic_from_filename(filename: str) -> str:
    return re.sub(r"^\d+_", "", filename.replace(".txt", "")).replace("_", " ").strip()


def chunk_document(text: str, filename: str) -> List[Dict[str, Any]]:
    """Split a raw TXT file into meaningful chunks, each with source/topic metadata."""
    topic = topic_from_filename(filename)
    clean = _SEP.sub("\n\n", _META.sub("", text))

    blocks = re.split(r"\n\s*\n", clean)
    chunks = []
    counter = 0

    for block in blocks:
        b = block.strip()
        if len(b) < 60:
            continue
        words = b.split()
        if len(words) > 280:
            for i in range(0, len(words), 200):
                sub = " ".join(words[i:i + 200])
                if len(sub) < 60:
                    continue
                counter += 1
                chunks.append(_make_chunk(filename, topic, counter, sub))
        else:
            counter += 1
            chunks.append(_make_chunk(filename, topic, counter, b))

    return chunks


def _make_chunk(filename: str, topic: str, counter: int, text: str) -> Dict[str, Any]:
    chunk_id = f"{filename}_{counter:02d}"
    return {
        "id": chunk_id,
        "text": text,
        "metadata": {
            "source": filename,
            "topic": topic,
            "chunk_id": chunk_id,
        },
    }


def load_all_chunks() -> List[Dict[str, Any]]:
    all_chunks: List[Dict[str, Any]] = []
    for filepath in sorted(glob.glob(os.path.join(DATA_DIR, "*.txt"))):
        filename = os.path.basename(filepath)
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            all_chunks.extend(chunk_document(content, filename))
        except Exception as e:
            print(f"[INGEST] error reading {filename}: {e}")
    return all_chunks


def build_vector_db(force_rebuild: bool = True) -> Dict[str, Any]:
    """Rebuild the BGE-M3 ChromaDB collection from data/*.txt."""
    os.makedirs(CHROMA_DIR, exist_ok=True)
    import chromadb

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if force_rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    try:
        collection = client.get_collection(COLLECTION_NAME)
        count = collection.count()
        if count > 0:
            print(f"[INGEST] collection '{COLLECTION_NAME}' already has {count} chunks.")
            return {"collection": COLLECTION_NAME, "chunks": count, "rebuilt": False}
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    chunks = load_all_chunks()
    if not chunks:
        print("[INGEST] no chunks found.")
        return {"collection": COLLECTION_NAME, "chunks": 0, "rebuilt": True}

    ids = [c["id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metas = [c["metadata"] for c in chunks]

    print(f"[INGEST] embedding {len(chunks)} chunks with {embeddings.model_name()} ...")
    vecs = embeddings.embed_texts(texts)

    # ChromaDB has an add limit; batch in chunks of 100.
    batch = 100
    for i in range(0, len(chunks), batch):
        collection.add(
            ids=ids[i:i + batch],
            embeddings=vecs[i:i + batch],
            documents=texts[i:i + batch],
            metadatas=metas[i:i + batch],
        )
    print(f"[INGEST] indexed {len(chunks)} chunks into '{COLLECTION_NAME}'.")
    return {"collection": COLLECTION_NAME, "chunks": len(chunks), "rebuilt": True}


def init_vector_db():
    """Lazy init used at startup — never rebuilds if the collection exists."""
    return build_vector_db(force_rebuild=False)