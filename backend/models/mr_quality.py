"""Marathi output quality guard for the local Navarasa translator.

The Navarasa 2B SFT model, on CPU, does not reliably produce natural Marathi: it can
emit Hindi or Konkani-dominant text, substitute the wrong crop (e.g. onion -> अंडी/आलू/
बाजरी), render FYM/manure as machinery, or hallucinate. These heuristics flag unsafe
output so the pipeline can retry or fall back to the (correct) grounded English answer.

Verification: the flags below were validated against real Navarasa outputs (see
evaluation/report.md "Prompt-Variant Tests") and show zero false positives on the
known-good spacing and one-shot examples.
"""
import re

# Forbidden crop substitutions (source domain is onion farming)
WRONG_CROP_MARKERS = ["आलू", "आलु", "बाजरी", "गहू", "गहु", "अंडी", "अंडे", "उबारी"]
# Machinery-for-manure markers
MACHINERY_MARKERS = [
    "फार्म-यंत्रणे", "मशीनरी", "यंत्रणा", "फार्म-मायने", "यंत्रे", "मशीन",
]
# Hindi-specific markers (not used in Marathi grammar)
HINDI_MARKERS = [
    "के लिए", "के लिये", "आवश्यकता होती", "बीज की", "की जाती", "हमारे", "हमें", "हम",
    "सकते हैं", "सकता है", "नहीं होती", "बहुत ज्यादा", "जाता है", "जाती है",
    "करना चाहिए", "होता है", "होती है", "के बारे", "में से", "तथा", "साधारण",
]
# Konkani-specific markers (Navarasa drifts to Konkani on some inputs)
KONKANI_MARKERS = [
    "आसतली", "आसता", "आसत", "आमी", "आमच्या", "खातीर", "घेवप", "नाशिल्ल्यान",
    "सादून", "ताकतिको", "आदार", "संगणकांतल्यो", "जावं", "वाडपा", "हांचो", "चवथ्या",
]

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def _count_markers(text: str, markers) -> int:
    return sum(1 for m in markers if m in text)


def mr_quality_flags(text: str) -> list:
    """Return a list of safety flags; empty list means the output is acceptable."""
    text = text or ""
    flags = []
    n_deva = len(DEVANAGARI_RE.findall(text))
    n_latin = len(LATIN_RE.findall(text))
    if n_deva == 0:
        flags.append("no_devanagari")
    n_wrong = _count_markers(text, WRONG_CROP_MARKERS)
    if n_wrong:
        flags.append(f"wrong_crop({n_wrong})")
    n_mach = _count_markers(text, MACHINERY_MARKERS)
    if n_mach:
        flags.append(f"machinery_for_manure({n_mach})")
    n_hin = _count_markers(text, HINDI_MARKERS)
    if n_hin:
        flags.append(f"hindi_drift({n_hin})")
    n_kon = _count_markers(text, KONKANI_MARKERS)
    if n_kon:
        flags.append(f"konkani_drift({n_kon})")
    ratio = n_deva / (n_deva + n_latin) if (n_deva + n_latin) else 0
    if 0 < ratio < 0.7:
        flags.append(f"low_deva_ratio({ratio:.2f})")
    # Repetition / degenerate-loop detection (e.g. "मऊ मऊ मऊ ..." spam)
    words = re.findall(r"\S+", text)
    if len(words) >= 12:
        from collections import Counter
        top = Counter(words).most_common(1)[0][1]
        if top >= max(4, int(len(words) * 0.5)):
            flags.append(f"repetition_spam(words={len(words)},top={top})")
    return flags


# Common unit tokens that must survive translation. Romanized or Devanagari forms.
_UNIT_PATTERNS = [
    r"\d+(?:\.\d+)?\s*(?:टन|ton|t/ha|kg|किलो|ग्रॅम|gm|सेंमी|cm|mm|मिमी|सेंटीमीटर|%)",
    r"\d+(?:\.\d+)?\s*(?:ppm|mg|g/ha|kg/ha|t/ha|days|दिवस|मीटर|m)",
    r"\d+(?:\.\d+)?\s*[ºC℃]",
    r"\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?",
]

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _normalize_token(tok: str) -> str:
    tok = re.sub(r"\s+", "", tok).lower()
    tok = tok.translate(_DEVANAGARI_DIGITS)
    # accept both 'ton' and 'tonnes'/'tonne'
    tok = re.sub(r"tonnes?$", "ton", tok)
    # convert common Devanagari unit words to their Latin form for cross-script matching
    tok = re.sub(r"टन$", "ton", tok)
    tok = re.sub(r"किलो$", "kg", tok)
    tok = re.sub(r"ग्रॅम$|ग्राम$", "g", tok)
    tok = re.sub(r"सेंमी$|सेंटीमीटर$", "cm", tok)
    tok = re.sub(r"मिमी$", "mm", tok)
    tok = re.sub(r"दिवस$", "days", tok)
    tok = re.sub(r"मीटर$", "m", tok)
    return tok


def mr_content_retained(source: str, translated: str) -> bool:
    """Heuristic check that the translation preserved the key numeric/unit content
    of the source answer. Navarasa frequently drops numbers/units or hallucinates
    unrelated content; this catches those semantic failures that keyword markers miss.
    """
    if not source or not translated:
        return False
    src_tokens = set()
    for pat in _UNIT_PATTERNS:
        for m in re.findall(pat, source, flags=re.IGNORECASE):
            src_tokens.add(_normalize_token(m))
    if not src_tokens:
        return True  # nothing numeric to check -> fall through to other checks
    tr_tokens = set()
    for pat in _UNIT_PATTERNS:
        for m in re.findall(pat, translated, flags=re.IGNORECASE):
            tr_tokens.add(_normalize_token(m))
    # At least half of the source numeric/unit tokens should appear (allow minor loss)
    kept = src_tokens & tr_tokens
    return len(kept) >= max(1, len(src_tokens) // 2)


def mr_output_safe(source: str, text: str) -> bool:
    """True if the Marathi output passed all safety + content-retention checks."""
    if mr_quality_flags(text or ""):
        return False
    if not mr_content_retained(source or "", text or ""):
        return False
    return True
