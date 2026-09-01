"""Live Website Fetcher & Farmer-Friendly Synthesizer for ICAR-DOGR Portal.

Source: https://www.dogr.res.in/index.php/component/content/article/onion-agropedia-2?layout=edit
Directly fetches live website data on demand, extracts relevant section text,
formats into clean bulleted advice, and translates fluently for English / Marathi.
"""

import urllib.request
import urllib.parse
import ssl
import json
import re
from html.parser import HTMLParser
from typing import Dict, Any, List, Optional

DOGR_URL = "https://www.dogr.res.in/index.php/component/content/article/onion-agropedia-2?layout=edit"

SECTION_KEYWORDS = [
    ("soil", "cands", "Climate & Soil"),
    ("climate", "cands", "Climate & Soil"),
    ("temperature", "cands", "Climate & Soil"),
    ("season", "seasons", "Seasons"),
    ("variety", "ovar", "Onion Varieties"),
    ("varieties", "ovar", "Onion Varieties"),
    ("nursery", "nur", "Nursery Management"),
    ("seedbed", "nur", "Nursery Management"),
    ("preparation", "preparation", "Field Preparation"),
    ("field", "preparation", "Field Preparation"),
    ("transplant", "transplanting", "Transplanting"),
    ("fertilizer", "fertilizers", "Fertilizers & Manures"),
    ("khat", "fertilizers", "Fertilizers & Manures"),
    ("manure", "fertilizers", "Fertilizers & Manures"),
    ("weed", "weeding", "Weeding & Herbicide"),
    ("irrigation", "irrigation", "Irrigation Management"),
    ("water", "irrigation", "Irrigation Management"),
    ("pani", "irrigation", "Irrigation Management"),
    ("crop", "cs", "Cropping Systems"),
    ("intercrop", "ic", "Intercropping"),
    ("disease", "pd", "Pests & Diseases"),
    ("pest", "pd", "Pests & Diseases"),
    ("thrips", "pd", "Pests & Diseases"),
    ("blotch", "pd", "Pests & Diseases"),
    ("rog", "pd", "Pests & Diseases"),
    ("grading", "grading", "Grading"),
    ("storage", "storage", "Storage Management"),
    ("store", "storage", "Storage Management"),
    ("sathvanuk", "storage", "Storage Management"),
]

# Cache live html for fast response
_live_html_cache: Optional[str] = None


class HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.text_parts = []
        self.skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer", "header"):
            self.skip = True
        elif tag in ("p", "h1", "h2", "h3", "h4", "li", "tr", "div", "br"):
            self.text_parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer", "header"):
            self.skip = False
        elif tag in ("p", "h1", "h2", "h3", "h4", "li", "tr", "div"):
            self.text_parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.text_parts.append(data)

    def get_text(self):
        raw = "".join(self.text_parts)
        lines = [line.strip() for line in raw.splitlines()]
        clean_lines = [line for line in lines if line and len(line) > 1]
        return "\n".join(clean_lines)


def fetch_live_dogr_html() -> str:
    """Fetch live html directly from ICAR-DOGR website."""
    global _live_html_cache
    if _live_html_cache:
        return _live_html_cache

    try:
        ssl_ctx = ssl._create_unverified_context()
        req = urllib.request.Request(
            DOGR_URL,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
        )
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="replace")
            if html and len(html) > 1000:
                _live_html_cache = html
                return html
    except Exception as e:
        print(f"[LIVE_FETCH] Warning fetching live URL ({e}). Falling back to indexed content.")
    return ""


def extract_live_section(query: str) -> Dict[str, str]:
    """Find matching section from live website content based on user query."""
    q_lower = query.lower()
    matched_anchor = "cands"
    matched_title = "Onion Cultivation"

    for kw, anchor, title in SECTION_KEYWORDS:
        if kw in q_lower:
            matched_anchor = anchor
            matched_title = title
            break

    html = fetch_live_dogr_html()
    if not html:
        return {"title": matched_title, "text": ""}

    # Parse anchor section in HTML
    pattern = rf'id="{matched_anchor}".*?(?=<a id=|<h\d|</body>|$)'
    match = re.search(pattern, html, re.DOTALL | re.IGNORECASE)

    if match:
        section_html = match.group(0)
        parser = HTMLTextExtractor()
        parser.feed(section_html)
        text = parser.get_text()
        return {"title": matched_title, "text": text}

    # Fallback to entire HTML parse
    parser = HTMLTextExtractor()
    parser.feed(html)
    return {"title": matched_title, "text": parser.get_text()}


def translate_to_marathi_fluent(text: str) -> str:
    """Translate English text to clean fluent Marathi (Devanagari)."""
    if not text:
        return ""
    if len(re.findall(r"[\u0900-\u097F]", text)) > len(text) * 0.3:
        return text

    try:
        ssl_ctx = ssl._create_unverified_context()
        encoded = urllib.parse.quote(text[:900])
        url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=mr&dt=t&q={encoded}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            translated = "".join([s[0] for s in data[0] if s and len(s) > 0 and s[0]])
            if translated and len(translated) > 5:
                return translated
    except Exception as e:
        print(f"[TRANSLATE_LIVE] Translation fallback: {e}")

    return text


def synthesize_live_farmer_response(query: str, raw_text: str, lang: str) -> str:
    """Format raw live website text into clean, structured farmer-friendly points."""
    if not raw_text:
        if lang == "mr":
            return "माझ्या उपलब्ध आय.सी.ए.आर.-डोगर (ICAR-DOGR) संकेतस्थळ माहितीनुसार याबाबत विशिष्ट माहिती मिळाली नाही."
        return "I couldn't retrieve specific information about this from the ICAR-DOGR website at this moment."

    # Filter text lines
    lines = [l.strip() for l in raw_text.splitlines() if l.strip() and len(l) > 10 and not l.startswith("TITLE:")]

    # Pick top relevant sentences
    key_points = []
    for line in lines:
        if len(key_points) >= 4:
            break
        # Avoid duplicate sentences
        if line not in key_points:
            key_points.append(line)

    if not key_points:
        summary_en = raw_text[:300]
    else:
        summary_en = "\n• " + "\n• ".join(key_points[:4])

    if lang == "mr":
        mr_points = translate_to_marathi_fluent(summary_en)
        return f"🌱 **आय.सी.ए.आर.-डोगर संकेतस्थळानुसार कांदा शेती मार्गदर्शन:**\n{mr_points}"

    return f"🌱 **ICAR-DOGR Official Website Guidance:**\n{summary_en}"
