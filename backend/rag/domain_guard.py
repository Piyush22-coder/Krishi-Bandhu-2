"""Domain guard: reject out-of-domain questions before touching the LLM.

Combines domain keywords + retrieval relevance + topic metadata. Configurable.
"""
import os
import re
from typing import Dict

from voice import language as langsvc

_TOKEN_RE = re.compile(r"[A-Za-z\u0900-\u097F]+")


def re_tokenize(text: str):
    return _TOKEN_RE.findall(text)

REJECT_EN = (
    "I can only answer questions related to onion farming and the agricultural topics "
    "covered by my knowledge base."
)
REJECT_MR = (
    "मी फक्त कांदा शेती आणि माझ्या कृषी ज्ञानसंचाशी संबंधित प्रश्नांची उत्तरे देऊ शकतो."
)

# Topic metadata of the 14 knowledge base files — used to whitelist in-domain topics.
ALLOWED_TOPICS = {
    "climate and soil", "seasons", "onion varieties", "nursery", "field preparation",
    "transplanting", "fertilizers", "weeding", "irrigation", "cropping system",
    "intercropping", "pests and diseases", "grading", "storage",
}


def rejection_message(language: str) -> str:
    return REJECT_MR if language == "mr" else REJECT_EN


def _keyword_score(query: str) -> float:
    """Fraction of query tokens matching the domain lexicon."""
    q = query.lower()
    hits = 0
    toks = [t for t in re_tokenize(q)]
    # Multi-word phrase matches
    for phrase in (langsvc.DOMAIN_KEYWORDS_EN + langsvc.DOMAIN_KEYWORDS_MR):
        if phrase in q:
            hits += 1
    base = max(len(toks), 1)
    # A strong single keyword is enough for short queries
    if hits >= 2 or (hits == 1 and len(toks) <= 3):
        return 1.0
    if hits >= 1:
        return 0.6
    return hits / max(base, 4) if hits else 0.0


def _roman_marathi_score(query: str) -> float:
    """Roman-Marathi queries are inherently on-topic onion farming questions."""
    if langsvc.is_roman_marathi(query):
        marker_hits = sum(1 for m in langsvc._ROMAN_MR_MARKERS if m in query.lower())
        # Strong marker presence => confidently in-domain
        if marker_hits >= 2:
            return 1.0
        if marker_hits == 1:
            return 0.8
    return 0.0


def _offtopic_trigger(query: str) -> bool:
    q = query.lower()
    if any(m in q for m in langsvc.OFFTOPIC_MARKERS):
        return True
    # Live-forecast weather (today/tomorrow) is out-of-domain; crop climate
    # suitability questions (containing an onion/crop anchor) are still allowed.
    if any(m in q for m in langsvc.OFFTOPIC_WEATHER):
        has_crop_anchor = (
            "कांदा" in q or "onion" in q or "पीक" in q or "पिकासाठी" in q
            or "crop" in q or "शेती" in q or "लागवड" in q or "suitab" in q
        )
        if not has_crop_anchor:
            return True
    return False


def _topic_is_allowed(metadata) -> bool:
    topic = (metadata or {}).get("topic", "") or (metadata or {}).get("category", "")
    return topic.strip().lower() in ALLOWED_TOPICS or topic.strip() != ""


def check_domain(query: str, best_chunks: list, best_score: float) -> Dict:
    """Return {allowed, score, reason}. `best_chunks` = top retrieved chunks."""
    kw = _keyword_score(query)
    rm = _roman_marathi_score(query)
    sim = float(best_score or 0.0)

    # Hard reject for blatant off-topic intent
    if _offtopic_trigger(query):
        print(f"[DOMAIN] relevance=offtopic allowed=false")
        return {"allowed": False, "score": 0.0, "reason": "offtopic"}

    topic_ok = True
    if best_chunks:
        metas = [c.get("metadata", {}) for c in best_chunks if isinstance(c, dict)]
        topic_ok = any(_topic_is_allowed(m) for m in metas)

    sim_threshold = float(os.environ.get("DOMAIN_SIM_THRESHOLD", "0.55"))
    kw_threshold = float(os.environ.get("DOMAIN_KW_THRESHOLD", "0.6"))

    score = max(kw, rm, sim)
    allowed = (score >= min(sim_threshold, kw_threshold)) and topic_ok
    print(f"[DOMAIN] relevance={score:.2f} allowed={allowed}")
    return {"allowed": allowed, "score": score, "reason": "in_domain" if allowed else "relevance"}