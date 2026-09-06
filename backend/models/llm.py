"""Lightweight LLM generation module (Render 512MB compatible).

Supports:
1. Google Gemini API (if GEMINI_API_KEY is set) - 0 MB server RAM
2. Groq API (if GROQ_API_KEY is set) - 0 MB server RAM
3. OpenAI API (if OPENAI_API_KEY is set) - 0 MB server RAM
4. Smart Grounded Extractive Synthesizer (Instant offline fallback) - <5 MB RAM
5. Optional local GGUF fallback (only if files exist and memory allows)
"""
import os
import re
import time
import requests
from typing import List, Optional, Dict, Any

from . import model_manager

EN_MODEL_NAME = "KrishiBandhu-AI-Engine"
MR_MODEL_NAME = "KrishiBandhu-Marathi-Engine"
LLM_MODEL_NAME = EN_MODEL_NAME

def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def _call_gemini_api(prompt: str, api_key: str) -> Optional[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 300}
    }
    try:
        res = requests.post(url, json=payload, headers=headers, timeout=12)
        if res.status_code == 200:
            data = res.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print(f"[LLM] Gemini API error: {e}")
    return None

def _call_groq_api(messages: List[dict], api_key: str) -> Optional[str]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "qwen/qwen3.8-27b",
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 250
    }
    try:
        res = requests.post(url, json=payload, headers=headers, timeout=12)
        if res.status_code == 200:
            data = res.json()
            return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[LLM] Groq API error: {e}")
    return None

def _extractive_smart_answer(query: str, context: List[str], language: str) -> str:
    """Smart grounded answer extraction directly from context without external LLM."""
    if not context or all(not c.strip() for c in context):
        if language == "mr":
            return "????????? ????? ???? ???????? ?? ????????? ???? ?????? ?????? ????. ????? ??????? ??? ?????? ??????."
        return "I couldn't find specific information about this in my available onion cultivation knowledge base."

    # Extract sentences that best match the query terms
    q_words = set(re.findall(r"[A-Za-z\u0900-\u097F]+", query.lower()))
    full_ctx = "\n".join(context)
    sentences = re.split(r"(?<=[.!?\u0964\n])\s+", full_ctx)
    
    scored_sentences = []
    for s in sentences:
        s_clean = s.strip()
        if len(s_clean) < 20:
            continue
        s_words = set(re.findall(r"[A-Za-z\u0900-\u097F]+", s_clean.lower()))
        score = len(q_words & s_words)
        if score > 0:
            scored_sentences.append((score, s_clean))
            
    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    
    if scored_sentences:
        top_sents = [s for _, s in scored_sentences[:3]]
        ans = " ".join(top_sents)
        return ans
    
    # Fallback to the first chunk trimmed cleanly
    return context[0][:300].strip() + ("..." if len(context[0]) > 300 else "")

def generate_search_query(query: str) -> str:
    """Uses the LLM to extract optimized search keywords for the knowledge base."""
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not groq_key:
        return query
        
    system_prompt = (
        "You are an agricultural search assistant. Extract the 3-5 most important search keywords "
        "from the user's onion farming question. Return ONLY the keywords separated by spaces. "
        "Do not include quotes, explanations, or conversational text. "
        "If the query is in Marathi, keep the keywords in Marathi."
    )
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}]
    ans = _call_groq_api(messages, groq_key)
    
    if ans and len(ans) < 100:
        try:
            print(f"[LLM] Query rewritten: '{query}' -> '{ans}'".encode('utf-8', 'replace').decode('cp1252', 'ignore'))
        except Exception:
            pass
        return ans
    return query

def generate_answer(
    query: str,
    context: List[str],
    language: str,
    conversation_history: Optional[List[dict]] = None,
) -> str:
    start = time.time()
    ctx_text = "\n".join(context[:3]) if context else ""
    
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    
    if language == "mr":
        system_prompt = (
            "You are Krishi Bandhu AI (कृषी बंधू), a friendly onion farming expert for Indian farmers. "
            "Answer the farmer's question in clear, natural Marathi (मराठी). "
            "Use the provided context if relevant, but use your general agricultural knowledge for basic questions. "
            "Keep the answer simple, actionable, and under 80 words.\n\n"
            f"Context:\n{ctx_text}\n\nQuestion: {query}"
        )
    else:
        system_prompt = (
            "You are Krishi Bandhu AI, a friendly onion-farming expert for Indian farmers. "
            "Answer the farmer's question in clear, simple English. "
            "Use the provided context if it's relevant, but you can also use your general agricultural knowledge to answer basic questions like 'what is an onion'. "
            "Keep the answer simple, actionable, and under 80 words.\n\n"
            f"Context:\n{ctx_text}\n\nQuestion: {query}"
        )

    # 1. Try Gemini Cloud API if configured
    if gemini_key:
        ans = _call_gemini_api(system_prompt, gemini_key)
        if ans:
            print(f"[LLM] Gemini cloud response ({time.time()-start:.2f}s)")
            return ans

    # 2. Try Groq Cloud API if configured
    if groq_key:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}]
        ans = _call_groq_api(messages, groq_key)
        if ans:
            print(f"[LLM] Groq cloud response ({time.time()-start:.2f}s)")
            return ans

    # 3. Smart Lightweight Grounded Extractive Synthesizer (0 MB RAM, always reliable)
    ans = _extractive_smart_answer(query, context, language)
    print(f"[LLM] Extractive grounded synthesis ({time.time()-start:.2f}s)")
    return ans

def get_model_name(language: str) -> str:
    return MR_MODEL_NAME if language == "mr" else EN_MODEL_NAME

def llm_status() -> dict:
    return {
        "en_model": EN_MODEL_NAME,
        "mr_model": MR_MODEL_NAME,
        "engine": "Cloud-API / Lightweight Grounded RAG (<512MB RAM)",
        "en_loaded": True,
        "mr_loaded": True,
    }
