import os
import glob
import re
import threading
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

# Load env variables
load_dotenv()
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

from models.llm import generate_answer, get_model_name, generate_search_query
from rag.hybrid_search import search as hybrid_search_kb

# In-memory session store
store: Dict[str, List[Dict[str, str]]] = {}
_store_lock = threading.Lock()

_rag_initialized = False
_rag_lock = threading.Lock()

def _is_marathi(text: str) -> bool:
    deva = len(re.findall(r"[\u0900-\u097F]", text)) if text else 0
    return deva > (len(text) * 0.15) if text else False

def _detect_lang(text: str, requested: str) -> str:
    if requested in ("en", "mr"):
        return requested
    return "mr" if _is_marathi(text) else "en"

def initialize_rag():
    """Initializes the RAG system (if needed by hybrid search)."""
    global _rag_initialized
    if _rag_initialized:
        return
    with _rag_lock:
        if _rag_initialized:
            return
        # Hybrid search handles its own initialization on first query.
        _rag_initialized = True
        print("[RAG] Ready to use advanced Hybrid RAG.")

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
    
    # 1. Optimize query for search using LLM
    search_query = generate_search_query(query)
    
    # 2. Retrieve relevant onion knowledge chunks using Advanced Hybrid Search
    matched_chunks = hybrid_search_kb(search_query, top_k=4)
    context_texts = [c["text"] for c in matched_chunks]
    
    sources = [
        {
            "title": c.get("metadata", {}).get("topic", "Onion Farming"),
            "category": "Onion Cultivation Guide",
            "source": c.get("metadata", {}).get("source", "data"),
            "score": c.get("score", 1.0)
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
        "rag_version": "krishi_bandhu_hybrid_v3"
    }

def clear_session(session_id: str):
    with _store_lock:
        if session_id in store:
            store[session_id] = []
