"""Centralized language detection + normalization.

Supports: en, mr, mixed, and practical Roman-Marathi detection.
The main retrieval path stays multilingual — queries are NOT translated to English.
"""
import re

DEVANAGARI = re.compile(r"[\u0900-\u097F]")

# Common Roman-Marathi words/suffixes used to heuristically detect transliterated Marathi.
_ROMAN_MR_MARKERS = [
    "aahe", "ahe", "aahot", "kandya", "kanda", "kand", "kandyala", "kandyachi", "kandyavar", "matibhumi", "mati", "zali", "jhali",
    "karava", "karave", "karavi", "pahije", "konti", "konte", "kontya", "kiti", "kase",
    "kashi", "kuthe", "saathi", "sathi", "sambandhi", "changle", "changli", "changle",
    "lagni", "lava", "lavaai", "payri", "payrya", "udbhav", "roga", "roge", "rog",
    "pikave", "paani", "pani", "khate", "khata", "sheti", "shi", "aahe", "jast", "kami",
    "vyavastha", "peksha", "mhanje", "kinva", "kiva", "pan", "tari", "tr", "nahi",
    "aata", "ata", "mala", "maze", "majhe", "tyala", "tyanna", "swata", "wata", "vata",
    "khup", "bhari", "chhan", "chaan", "yeth", "teth", "dis", "divas", "mahina", "varsha",
    "paus", "pavs", "ushna", "garmi", "thaandi", "thandi", "ol", "kay", "kaay",
    # Extended: question words, crop/fertilizer terms, common verbs, transliteration variants
    "konta", "konata", "konda", "kevha", "kewha", "kuthlya", "kuthala", "kaay", "kaaya",
    "khat", "khad", "bee", "biyane", "nursari", "lagvad", "lagvdi", "rovy", "roya",
    "pika", "pikachya", "kadani", "kadhn", "sathvan", "sathvani", "sathvaycha", "sathvanyasathi", "sathvaychi",
    "thembvay", "thamba", "vapar", "vaparava", "vaparave", "vaprayla", "lavayla", "lavaychi", "karayla",
    "karaycha", "dyaycha", "dyaychi", "dyayche", "dhyava", "deyava", "theway", "zala", "jale", "zale", "zhala", "jar",
    "havi", "asel", "astat", "wapsa", "dar", "gat", "kadhi", "kontyala", "bhima", "chawl", "chawali",
]

# Domain keywords (English + Marathi) for the domain guard.
DOMAIN_KEYWORDS_EN = [
    "onion", "kanda", "soil", "climate", "season", "kharif", "rabi", "variety", "nursery",
    "seed", "seedling", "transplant", "fertilizer", "fertiliser", "npk", "nitrogen",
    "phosphorus", "potash", "fym", "manure", "vermicompost", "weed", "weeding", "herbicide",
    "irrigation", "drip", "sprinkler", "water", "pest", "disease", "fungus", "fungal",
    "virus", "thrips", "blotch", "anthracnose", "blight", "mildew", "grading", "storage",
    "harvest", "crop", "cropping", "intercrop", "rotation", "bed", "bbf", "bulb", "pH",
    "drainage", "loam", "field", "planting", "soil-borne", "foliar", "spray", "pesticide",
    "insecticide", "fungicide", "mancozeb", "profenofos", "fipronil", "benomyl", "sulphur",
    "sulfur", "khilla", "nursery bed", "yield", "acre", "hectare", "per ha", "treatment",
    "damping", "mite", "curling", "yellow", "spot", "root", "growth", "mature", "harvesting",
]

DOMAIN_KEYWORDS_MR = [
    "कांदा", "कांदे", "माती", "हवामान", "हंगाम", "खरिप", "रब्बी", "वाण", "रोपवाटिका",
    "बियाणे", "रोपे", "लागवड", "पुनर्लागवड", "खत", "खते", "नत्र", "फॉस्फरस", "पोटॅश",
    "शेणखत", "कंपोस्ट", "गांडूळ खत", "तण", "तणनाशक", "सिंचन", "ठिबक", "तुषार", "पाणी",
    "कीड", "किड", "रोग", "बुरशी", "जिवाणू", "विषाणू", "फुलकिडे", "करपा", "अँथ्रॅकनोज",
    "प्रतवारी", "साठवणूक", "साठवण", "काढणी", "पीक", "आंतरपीक", "फेरपालट", "गादीवाफा",
    "वाफा", "कांदाबीज", "फवारणी", "कीटकनाशक", "बुरशीनाशक", "मकाँझेब", "प्रोफेनोफॉस",
    "फिप्रोनिल", "बेनोमिल", "गंधक", "झाडणी", "उत्पादन", "हेक्टर", "एकर", "लक्षण", "पान",
]

# Off-topic sentinels that should be rejected even if a keyword accidentally matches.
OFFTOPIC_MARKERS = [
    "java program", "python program", "capital of", "prime minister", "joke", "poem",
    "who invented", "who is", "world cup", "movie", "song", "recipe", "translate this",
    "कविता", "गाणे", "पंतप्रधान", "विनोद", "चित्रपट",
]

# Live-forecast weather intent: asking for TODAY's/tomorrow's/tonight's weather is
# out-of-domain (we have no forecast data), whereas climate *suitability* for onion
# (e.g. "कांद्यासाठी कोणता हवामान योग्य?") is in-domain. This list targets only the
# forecast sense, so onion-climate questions are still allowed.
OFFTOPIC_WEATHER = [
    "weather today", "weather today's", "today's weather", "weather forecast",
    "tomorrow weather", "weather tomorrow", "tonight weather", "rain today",
    "will it rain", "is it raining", "current weather", "weather now",
    "आज हवामान", "आजचे हवामान", "उद्याचे हवामान", "उद्या हवामान", "हवामान अंदाज",
    "पाऊस पडेल", "पाऊस पडतोय", "पाऊस पडत आहे", "आज पाऊस", "हवामान कसे",
    "हवामान काय", "हवामान चालू", "आजचे तापमान", "आज तापमान",
]


def normalize_lang(value) -> str:
    """Normalize language labels to en / mr."""
    if not value:
        return "en"
    v = str(value).strip().lower()
    if v in ("mr", "mr-in", "mr_in", "marathi", "मराठी"):
        return "mr"
    return "en"


def detect_language(text: str) -> str:
    """Detect en / mr / mixed from query text (Devanagari + Roman-Marathi heuristics)."""
    if not text:
        return "en"
    dev_chars = len(DEVANAGARI.findall(text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    total = dev_chars + latin_chars
    if total == 0:
        return "en"
    dev_ratio = dev_chars / total

    if dev_ratio > 0.4 and latin_chars > 20:
        return "mixed"
    if dev_ratio > 0.15:
        return "mr"

    # Latin script: check Roman Marathi markers
    words = set(re.findall(r"[A-Za-z]+", text.lower()))
    marker_hits = sum(1 for m in _ROMAN_MR_MARKERS if m in words)
    if marker_hits >= 2 or (marker_hits == 1 and len(words) <= 8):
        return "mr"
    return "en"


def is_roman_marathi(text: str) -> bool:
    return detect_language(text) == "mr" and not DEVANAGARI.search(text)