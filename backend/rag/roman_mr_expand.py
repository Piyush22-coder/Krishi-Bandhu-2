"""Roman-Marathi -> English agricultural query expansion.

Roman-Marathi queries (Latin-script Marathi, e.g. "kandya sathi kiti khat dyawe?")
retrieve poorly against the English/Devanagari knowledge base: BGE-M3 embeddings do
not map the transliteration close to the English chunk vocabulary, and BM25 finds
zero exact-match candidates. Expanding the retrieval query with the English
equivalents of the recognized Roman-Marathi terms dramatically improves recall.

Only used to build the RETRIEVAL query. The answer language is unaffected.
"""
import re

_ROMAN_EN = {
    # crop / soil
    "kanda": "onion", "kandya": "onion", "kand": "onion", "kandya chi": "onion",
    "mati": "soil", "matibhumi": "soil", "matit": "soil", "mritya": "soil",
    # fertilizer
    "khat": "fertilizer", "khad": "fertilizer", "khate": "fertilizer", "khatsathi": "fertilizer",
    "sheen khat": "farmyard manure fym", "sheenkhat": "farmyard manure fym",
    "shenkhat": "farmyard manure fym", "natra": "nitrogen", "sphurad": "phosphorus",
    "palash": "potash", "vermicompost": "vermicompost", "kempost": "compost",
    "gandul khat": "vermicompost",
    # water / irrigation
    "pani": "water irrigation", "paani": "water irrigation", "disanni": "days interval",
    "sichan": "irrigation", "thibak": "drip irrigation",
    # nursery / transplanting / planting
    "nursari": "nursery", "nursery": "nursery", "rop": "seedling", "ropa": "seedling",
    "rovy": "seedling", "ropvati": "nursery", "lagvad": "planting", "lagvadi": "planting",
    "lagvaychi": "planting transplant", "lagvayla": "planting", "vel": "time season",
    "veli": "time season", "bee": "seed", "biyane": "seed",
    # varieties / seasons
    "jaat": "variety", "jati": "variety", "konti": "which", "kharip": "kharif season",
    "rabbi": "rabi season", "hangam": "season", "hngam": "season",
    # pests / diseases
    "valali": "curl leaf", "valalya": "curl", "valan": "curl", "paane": "leaves leaf",
    "pane": "leaves", "thrips": "thrips", "karpa": "blight", "rog": "disease",
    "roga": "disease", "kee": "pest", "kida": "pest", "kidi": "pest",
    "papda": "mildew", "pandhare": "white patch", "chitte": "spot", "dambing": "damping off",
    # storage / grading / harvest
    "sathvava": "storage store", "sathvani": "storage", "sathvana": "storage",
    "pratavari": "grading", "kadhani": "harvesting", "kadni": "harvesting",
    # weeding / spraying
    "tan": "weed", "tanni": "weed", "tanniyashat": "weed control", "favarani": "spray",
    "phavarani": "spray", "kitanashak": "insecticide", "burashinashak": "fungicide",
    # climate / general
    "havaman": "climate weather", "paus": "rainfall", "pavs": "rain", "tapan": "temperature",
    "ushna": "temperature", "garmi": "hot weather", "thandi": "cold weather",
    "kiti": "how much", "kase": "how", "kashi": "how", "kaay": "what", "kay": "what",
    "konte": "which", "konta": "which", "kasala": "how",
    "sathi": "for", "pikasathi": "for crop", "pika": "crop", "pik": "crop",
    "changla": "good", "changli": "good", "changle": "good", "chhaan": "good",
    "utpadan": "yield", "utpanna": "yield", "vadhan": "growth",
    "taka": "yield production", "tar": "then", "hektar": "hectare", "acre": "acre",
}


def expand_roman_marathi(query: str) -> str:
    """Return an expanded retrieval query appending English terms for recognized
    Roman-Marathi words. If no Roman-Marathi term is recognized, returns the input.
    """
    q = query.lower().strip()
    if not q or re.search(r"[\u0900-\u097F]", q):
        return q
    words = re.findall(r"[a-z]+", q)
    if not words:
        return q
    expansions = []
    for w in set(words):
        if w in _ROMAN_EN:
            expansions.append(_ROMAN_EN[w])
    if not expansions:
        return q
    # dedupe, preserve order of first occurrence in the query
    seen = set()
    ordered = []
    for w in words:
        if w in _ROMAN_EN:
            term = _ROMAN_EN[w]
            if term not in seen:
                seen.add(term)
                ordered.append(term)
    expanded = f"{q} {' '.join(ordered)}"
    return expanded
