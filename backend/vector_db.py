import os
import glob
import re
from typing import List, Dict, Any
from embeddings import generate_embeddings

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

_chroma_collection = None
_local_vector_cache = []

def init_vector_db():
    global _chroma_collection, _local_vector_cache
    os.makedirs(CHROMA_DIR, exist_ok=True)
    
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        
        # Reset / recreate collection to enforce new fine-grained topic chunking
        try:
            client.delete_collection("onion_knowledge_base")
        except Exception:
            pass
            
        _chroma_collection = client.create_collection(
            name="onion_knowledge_base",
            metadata={"hnsw:space": "cosine"}
        )
        print("ChromaDB collection initialized. Indexing fine-grained single-topic chunks...")
        index_knowledge_base()
    except Exception as e:
        print(f"ChromaDB initialization note ({e}). Using in-memory vector store.")
        index_knowledge_base_local()

def chunk_text_semantic(text: str, filename: str) -> List[Dict[str, Any]]:
    """
    Fine-Grained Single-Topic Chunking:
    Splits TXT files into single distinct topics (e.g. Climate separate from Soil, Soil separate from Fertilizer).
    Cleans metadata, category, title, and section headers so raw metadata is NEVER stored in chunk body text.
    """
    category_clean = re.sub(r'^\d+_', '', filename.replace(".txt", "")).replace("_", " ").title()
    
    # 1. Strip raw metadata blocks (CATEGORY:, TITLE:, KEYWORDS:, SECTION:)
    clean_content = re.sub(r'^(CATEGORY|TITLE|KEYWORDS|SECTION|HEADING|FILE|DOCUMENT):.*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    clean_content = re.sub(r'={5,}', '\n\n', clean_content)
    
    # 2. Split by paragraphs / distinct double-newline blocks
    raw_blocks = clean_content.split('\n\n')
    chunks = []
    chunk_counter = 0

    for block in raw_blocks:
        block_text = block.strip()
        # Remove any lingering header markers
        block_text = re.sub(r'^(CATEGORY|TITLE|KEYWORDS|SECTION|HEADING):.*$', '', block_text, flags=re.IGNORECASE).strip()
        
        if len(block_text) < 50:
            continue
            
        # Ensure single distinct topic chunk (~100 to 250 words)
        words = block_text.split()
        if len(words) > 300:
            # Sub-split long blocks into 150-word single-topic pieces
            for i in range(0, len(words), 150):
                sub_words = words[i:i + 150]
                sub_text = " ".join(sub_words)
                chunk_counter += 1
                chunks.append({
                    "id": f"{filename}__c{chunk_counter}",
                    "text": sub_text,
                    "metadata": {
                        "filename": filename,
                        "category": category_clean
                    }
                })
        else:
            chunk_counter += 1
            chunks.append({
                "id": f"{filename}__c{chunk_counter}",
                "text": block_text,
                "metadata": {
                    "filename": filename,
                    "category": category_clean
                }
            })
            
    return chunks

def index_knowledge_base():
    global _chroma_collection
    txt_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
    all_chunks = []
    
    for filepath in txt_files:
        filename = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            chunks = chunk_text_semantic(content, filename)
            all_chunks.extend(chunks)
            
    if not all_chunks:
        return
        
    ids = [c["id"] for c in all_chunks]
    texts = [c["text"] for c in all_chunks]
    metadatas = [c["metadata"] for c in all_chunks]
    
    print(f"Generating embeddings for {len(all_chunks)} fine-grained single-topic chunks...")
    embeddings = generate_embeddings(texts)
    
    if _chroma_collection is not None:
        try:
            _chroma_collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )
            print(f"Successfully indexed {len(all_chunks)} fine-grained single-topic chunks into ChromaDB!")
        except Exception as e:
            print(f"ChromaDB add note: {e}")
            
    index_knowledge_base_local(all_chunks, embeddings)

def index_knowledge_base_local(chunks=None, embeddings=None):
    global _local_vector_cache
    _local_vector_cache.clear()
    
    if chunks is None or embeddings is None:
        txt_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
        chunks = []
        for filepath in txt_files:
            filename = os.path.basename(filepath)
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                chunks.extend(chunk_text_semantic(content, filename))
        texts = [c["text"] for c in chunks]
        embeddings = generate_embeddings(texts)
        
    for i, c in enumerate(chunks):
        _local_vector_cache.append({
            "id": c["id"],
            "text": c["text"],
            "metadata": c["metadata"],
            "embedding": embeddings[i]
        })

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    dot = sum(a*b for a,b in zip(v1, v2))
    norm1 = sum(a*a for a in v1) ** 0.5 or 1.0
    norm2 = sum(b*b for b in v2) ** 0.5 or 1.0
    return dot / (norm1 * norm2)

def search_vector_db(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """
    Strict Reduced Retrieval: Top K = 2 (or K = 3 max for detailed queries).
    Retrieves only hyper-specific single-topic chunks.
    """
    global _chroma_collection, _local_vector_cache
    query_emb = generate_embeddings([query])[0]
    
    if _chroma_collection is not None and _chroma_collection.count() > 0:
        try:
            results = _chroma_collection.query(
                query_embeddings=[query_emb],
                n_results=top_k
            )
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            
            output = []
            for doc, meta, dist in zip(docs, metas, distances):
                output.append({
                    "text": doc,
                    "metadata": meta,
                    "score": 1.0 - dist if dist <= 1.0 else dist
                })
            return output
        except Exception:
            pass
            
    if not _local_vector_cache:
        index_knowledge_base_local()
        
    scored = []
    for item in _local_vector_cache:
        sim = cosine_similarity(query_emb, item["embedding"])
        scored.append({
            "text": item["text"],
            "metadata": item["metadata"],
            "score": sim
        })
        
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
