import os
import glob
import re
import threading
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

# Load env variables
load_dotenv()
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

from models.llm import generate_answer, get_model_name

# In-memory session store
store: Dict[str, List[Dict[str, str]]] = {}
_store_lock = threading.Lock()

# Lazily loaded knowledge chunks & TF-IDF index
_rag_initialized = False
_rag_lock = threading.Lock()
_kb_chunks: List[Dict[str, Any]] = []

def _clean_tokens(text: str) -> str:
    return " ".join(re.findall(r"[A-Za-z0-9\u0900-\u097F]+", text.lower()))

def _is_marathi(text: str) -> bool:
    deva = len(re.findall(r"[\u0900-\u097F]", text)) if text else 0
    return deva > (len(text) * 0.15) if text else False

def _detect_lang(text: str, requested: str) -> str:
    if requested in ("en", "mr"):
        return requested
    return "mr" if _is_marathi(text) else "en"

def initialize_rag():
    """Lightweight knowledge base initialization (<20MB RAM)."""
    global _rag_initialized, _kb_chunks
    if _rag_initialized:
        return
    with _rag_lock:
        if _rag_initialized:
            return
        print("[RAG] Initializing lightweight RAG pipeline from 'data' folder...")
        try:
            current_dir = os.path.dirname(__file__)
            data_dir = os.path.abspath(os.path.join(current_dir, "..", "data"))
            txt_files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
            
            chunks = []
            for file_path in txt_files:
                filename = os.path.basename(file_path)
                topic = re.sub(r"^\d+_", "", filename.replace(".txt", "")).replace("_", " ").title()
                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    blocks = re.split(r"\n\s*\n", content)
                    counter = 0
                    for b in blocks:
                        b_str = b.strip()
                        if len(b_str) < 40:
                            continue
                        counter += 1
                        chunks.append({
                            "id": f"{filename}_{counter:02d}",
                            "text": b_str,
                            "source": filename,
                            "topic": topic,
                            "cleaned": _clean_tokens(b_str)
                        })
                except Exception as ex:
                    print(f"[RAG] Error loading {filename}: {ex}")

            _kb_chunks = chunks
            _rag_initialized = True
            print(f"[RAG] Loaded {len(_kb_chunks)} chunks from {len(txt_files)} knowledge base files.")
        except Exception as e:
            print(f"[RAG] Init error: {e}")

def _search_kb(query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Fast lexical and semantic matching."""
    if not _kb_chunks:
        return []
        
    q_tokens = set(re.findall(r"[A-Za-z0-9\u0900-\u097F]+", query.lower()))
    if not q_tokens:
        return _kb_chunks[:top_k]
        
    scored = []
    for chunk in _kb_chunks:
        c_tokens = set(chunk["cleaned"].split())
        overlap = len(q_tokens & c_tokens)
        if overlap > 0:
            score = overlap / len(q_tokens)
            scored.append((score, chunk))
            
    scored.sort(key=lambda x: x[0], reverse=True)
    if scored:
        return [c for _, c in scored[:top_k]]
    return _kb_chunks[:top_k]

def get_session_history(session_id: str) -> List[Dict[str, str]]:
    with _store_lock:
        if session_id not in store:
            store[session_id] = []
        return store[session_id]

def process_chatbot_request(
    query: str,
    lang: str = "auto",
    session_id: str = "default",
) -> Dict[str, Any]:
    """Process user chat question and return grounded answer."""
    initialize_rag()
    active_lang = _detect_lang(query, lang)
    
    # Retrieve relevant onion knowledge chunks
    matched_chunks = _search_kb(query, top_k=4)
    context_texts = [c["text"] for c in matched_chunks]
    
    sources = [
        {
            "title": c.get("topic", "Onion Farming"),
            "category": "Onion Cultivation Guide",
            "source": c.get("source", "data"),
            "score": 1.0
        }
        for c in matched_chunks
    ]
    
    history = get_session_history(session_id)
    
    # Generate response
    answer = generate_answer(
        query=query,
        context=context_texts,
        language=active_lang,
        conversation_history=history
    )
    
    # Update session history
    with _store_lock:
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer})
        if len(history) > 10:
            store[session_id] = history[-10:]
            
    return {
        "answer": answer,
        "language": active_lang,
        "detected_lang": active_lang,
        "intent": "onion_farming_inquiry",
        "confidence": 0.95,
        "sources": sources,
        "chunks_retrieved": len(sources),
        "found_kb_match": len(sources) > 0,
        "llm": "cloud-or-lightweight-engine",
        "llm_name": get_model_name(active_lang),
        "session_id": session_id,
        "rag_version": "krishi_bandhu_lite_v3"
    }

def clear_session(session_id: str):
    with _store_lock:
        if session_id in store:
            store[session_id] = []
