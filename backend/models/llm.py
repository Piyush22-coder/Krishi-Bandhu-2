"""Local LLMs (GGUF via llama.cpp) with strict RAG-grounding prompts.

Dual-model routing by language:
  - English  -> Qwen/Qwen2.5-1.5B-Instruct-GGUF (q4_k_m): strong instruction-following,
                clean grounded RAG answers in English.
  - Marathi  -> Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0 (Q4_K_M):
                SFT on 15 Indian languages; produces grammatical, natural Marathi.

Both are non-gated, Apache/Gemma-terms licensed, and quantized for CPU inference.
Each model is loaded once and cached by the model manager.
"""
import os
import time
from pathlib import Path
from typing import List, Optional

from . import model_manager

LLM_MODEL_DIR = Path(__file__).resolve().parent / "llm_models"

# English model
EN_MODEL_NAME = os.environ.get("EN_LLM_MODEL", "Qwen2.5-1.5B-Instruct")
EN_MODEL_FILE = os.environ.get("EN_LLM_FILE", "qwen2.5-1.5b-instruct-q4_k_m.gguf")

# Marathi model (translator)
MR_MODEL_NAME = os.environ.get("MR_LLM_MODEL", "Indic-gemma-2b-SFT-Navarasa-2.0")
MR_MODEL_FILE = os.environ.get("MR_LLM_FILE", "Q4_K_M.gguf")

LLM_MAX_NEW_TOKENS = int(os.environ.get("LLM_MAX_NEW_TOKENS", "256"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.3"))
LLM_TOP_P = float(os.environ.get("LLM_TOP_P", "0.9"))
LLM_REPEAT_PENALTY = float(os.environ.get("LLM_REPEAT_PENALTY", "1.3"))
LLM_THREADS = int(os.environ.get("LLM_THREADS", "0"))  # 0 = auto

LLM_MODEL_NAME = EN_MODEL_NAME  # reported default for /api/models/status


def _model_path(filename: str) -> Path:
    return LLM_MODEL_DIR / filename


def _load_file(filename: str):
    from llama_cpp import Llama

    path = _model_path(filename)
    if not path.exists():
        raise FileNotFoundError(f"GGUF model not found: {path}")
    model = Llama(
        model_path=str(path),
        n_ctx=2048,
        n_threads=LLM_THREADS or None,
        verbose=False,
        n_gpu_layers=0,  # CPU-only (no CUDA on this machine)
    )
    model.name = filename
    return model


def get_llm(language: str):
    """Return the cached model appropriate for the language."""
    key = "llm_mr" if language == "mr" else "llm_en"
    filename = MR_MODEL_FILE if language == "mr" else EN_MODEL_FILE
    return model_manager.load_model_once(key, lambda: _load_file(filename))


def build_en_messages(query: str, context: List[str],
                      conversation_history: Optional[List[dict]] = None,
                      short: bool = False) -> List[dict]:
    """Chat messages for the Qwen2.5-Instruct model."""
    ctx = "\n".join(f"- {c}" for c in context) if context else "[No relevant context available]"
    brevity = " Keep the answer under 2-3 short sentences or bullet points." if short else " Keep the answer simple, direct and under 100 words."
    system = (
        "You are Krishi Bandhu AI, a friendly onion-farming expert speaking directly to an Indian farmer. "
        "Answer the farmer's question using ONLY the factual information in the context provided. "
        "Rules:\n"
        "- Never invent facts, dosages, chemical names, or recommendations.\n"
        "- Avoid long research paper terminology or dumping entire documents.\n"
        "- Give clear, simple, actionable, and practical guidance for the farmer.\n"
        "- If the context does not contain the answer, politely state: 'I couldn't find specific information about this in my available onion knowledge base.'\n"
        f"- Reply in plain, simple English.{brevity}"
    )
    messages: List[dict] = [{"role": "system", "content": system}]
    if conversation_history:
        for msg in conversation_history[-6:]:
            role = "user" if msg.get("role") == "user" else "assistant"
            messages.append({"role": role, "content": msg.get("content", "")})
    messages.append({"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {query}"})
    return messages


def _build_mr_prompt(text: str) -> str:
    """Instruction prompt that produces clean, farmer-friendly Marathi from Navarasa."""
    instruction = (
        "You are translating a simple farming answer into clear, natural Marathi (मराठी) "
        "for an Indian onion farmer. Rules:\n"
        "- Write in proper Marathi grammar and Devanagari script. Do NOT write in Hindi.\n"
        "- Always translate 'onion' as 'कांदा'.\n"
        "- Preserve agricultural terms, variety names (e.g. Bhima Super, Bhima Dark Red), fertilizers, dosages, and numbers exactly.\n"
        "- Keep the tone respectful, simple, and direct for a farmer.\n"
        "- Do not invent, add, or remove facts.\n"
    )
    return f"### Instruction:\n{instruction}\n\n### Input:\n{text}\n\n## Response:\n"


def _translate_mr_guard(text: str) -> str:
    """Translate a grounded English answer to Maratha via Navarasa SFT with quality guard.

    Retries at lower temperature; if still unsafe, returns empty string.
    """
    from .mr_quality import mr_output_safe

    llm = get_llm("mr")
    prompt = _build_mr_prompt(text)
    attempts = [
        {"temperature": LLM_TEMPERATURE, "repeat_penalty": LLM_REPEAT_PENALTY},
        {"temperature": 0.1, "repeat_penalty": 1.1},
    ]
    for attempt in attempts:
        output = llm(
            prompt,
            max_tokens=LLM_MAX_NEW_TOKENS,
            temperature=attempt["temperature"],
            top_p=LLM_TOP_P,
            repeat_penalty=attempt["repeat_penalty"],
            echo=False,
            stop=["<eos>", "<end_of_turn>"],
        )
        candidate = (output.get("choices") or [{}])[0].get("text", "").strip()
        if candidate and mr_output_safe(text, candidate):
            return candidate
    return ""


def _translate_mr_simple(text: str) -> str:
    """Translate a grounded English answer to Marathi via Navarasa SFT **without** the quality guard.

    Use this when the user prefers Marathi output over English fallback, accepting that
    the translation may contain minor issues (Hindi-drift, wrong crop substitutions, etc.)
    but will always return a Marathi response instead of English.
    """
    llm = get_llm("mr")
    prompt = _build_mr_prompt(text)
    output = llm(
        prompt,
        max_tokens=LLM_MAX_NEW_TOKENS,
        temperature=0.1,        # low temperature for more deterministic output
        top_p=LLM_TOP_P,
        repeat_penalty=1.1,
        echo=False,
        stop=["<eos>", "<end_of_turn>"],
    )
    candidate = (output.get("choices") or [{}])[0].get("text", "").strip()
    return candidate if candidate else ""


def generate_answer(
    query: str,
    context: List[str],
    language: str,
    conversation_history: Optional[List[dict]] = None,
) -> str:
    """Generate a grounded answer from the local GGUF LLM. Empty string on failure.

    For Marathi, first produce a grounded English answer with Qwen2.5, then
    translate it to Marathi with the Navarasa SFT model.
    """
    start = time.time()
    llm_en = get_llm("en")

    if language == "mr":
        en_messages = build_en_messages(query, context[:1], conversation_history, short=True)
        out = llm_en.create_chat_completion(
            messages=en_messages,
            max_tokens=LLM_MAX_NEW_TOKENS,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
            repeat_penalty=LLM_REPEAT_PENALTY,
            stop=["<|endoftext|>"],
        )
        en_answer = (out.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
        if en_answer:
            # Try quality-guarded translation first
            mr_answer = _translate_mr_guard(en_answer)
            if mr_answer:
                answer = mr_answer
            else:
                # Guard failed: try simple translation (always returns Marathi, may have issues)
                mr_answer_simple = _translate_mr_simple(en_answer)
                if mr_answer_simple:
                    answer = mr_answer_simple
                    print("[LLM] Marathi translation guard failed; using simple translation fallback")
                else:
                    # Both failed: return the correct grounded English answer
                    answer = en_answer
                    print("[LLM] Marathi translation failed both paths; returning English fallback")
            model_name = MR_MODEL_NAME
        else:
            answer = ""
        model_name = MR_MODEL_NAME
    else:
        messages = build_en_messages(query, context, conversation_history)
        output = llm_en.create_chat_completion(
            messages=messages,
            max_tokens=LLM_MAX_NEW_TOKENS,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
            repeat_penalty=LLM_REPEAT_PENALTY,
            stop=["<|endoftext|>"],
        )
        answer = (output.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
        model_name = EN_MODEL_NAME

    elapsed = time.time() - start
    print(f"[LLM] model={model_name} latency={elapsed:.1f}s lang={language}")
    return answer


def get_model_name(language: str) -> str:
    return MR_MODEL_NAME if language == "mr" else EN_MODEL_NAME


def llm_status() -> dict:
    return {
        "en_model": EN_MODEL_NAME,
        "mr_model": MR_MODEL_NAME,
        "en_loaded": model_manager.get_model("llm_en") is not None,
        "mr_loaded": model_manager.get_model("llm_mr") is not None,
    }
