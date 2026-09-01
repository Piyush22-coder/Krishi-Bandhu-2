"""Scraper script for ICAR-DOGR Onion Agropedia using standard Python libraries.

Source: https://www.dogr.res.in/index.php/component/content/article/onion-agropedia-2?layout=edit
Parses structured onion cultivation topics from the DOGR portal, cleans HTML tags,
formats text into clean txt files under data/, and rebuilds the vector database.
"""

import os
import re
import urllib.request
from html.parser import HTMLParser

URL = "https://www.dogr.res.in/index.php/component/content/article/onion-agropedia-2?layout=edit"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data")

SECTION_MAP = [
    ("01_climate_and_soil.txt", "cands", "Climate and Soil"),
    ("02_seasons.txt", "seasons", "Seasons"),
    ("03_onion_varieties.txt", "ovar", "Onion Varieties"),
    ("04_nursery.txt", "nur", "Nursery"),
    ("05_field_preparation.txt", "preparation", "Field Preparation"),
    ("06_transplanting.txt", "transplanting", "Transplanting"),
    ("07_fertilizers.txt", "fertilizers", "Fertilizers"),
    ("08_weeding.txt", "weeding", "Weeding"),
    ("09_irrigation.txt", "irrigation", "Irrigation"),
    ("10_cropping_system.txt", "cs", "Cropping System"),
    ("11_intercropping.txt", "ic", "Intercropping"),
    ("12_pests_and_diseases.txt", "pd", "Pests & Diseases"),
    ("13_grading.txt", "grading", "Grading"),
    ("14_storage.txt", "storage", "Storage"),
]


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


def strip_html_tags(html_str: str) -> str:
    parser = HTMLTextExtractor()
    parser.feed(html_str)
    return parser.get_text()


def extract_div_by_id(html_content: str, div_id: str) -> str:
    pattern = re.compile(rf'<div[^>]*\bid=["\']{div_id}["\'][^>]*>(.*?)</div>\s*<!--', re.DOTALL | re.IGNORECASE)
    match = pattern.search(html_content)
    if match:
        return match.group(1)
    
    # Alternative boundary search
    pattern_alt = re.compile(rf'id=["\']{div_id}["\'](.*?)<div id=', re.DOTALL | re.IGNORECASE)
    match_alt = pattern_alt.search(html_content)
    if match_alt:
        return match_alt.group(1)
    
    return ""


def fetch_and_extract_agropedia() -> bool:
    print(f"[SCRAPE] Fetching website content from {URL} ...")
    os.makedirs(DATA_DIR, exist_ok=True)

    import ssl
    ssl_context = ssl._create_unverified_context()

    req = urllib.request.Request(
        URL,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
    )

    try:
        with urllib.request.urlopen(req, context=ssl_context, timeout=20) as response:
            html_content = response.read().decode("utf-8", errors="ignore")
    except Exception as e:
        print(f"[SCRAPE] Error fetching URL: {e}.")
        return False

    extracted_count = 0
    for filename, section_id, title in SECTION_MAP:
        raw_section = extract_div_by_id(html_content, section_id)
        if raw_section:
            cleaned = strip_html_tags(raw_section)
            file_path = os.path.join(DATA_DIR, filename)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"SOURCE: ICAR-DOGR Onion Agropedia ({URL})\n")
                f.write(f"TITLE: {title}\n\n")
                f.write(cleaned)
                f.write("\n")
            extracted_count += 1
            print(f"[SCRAPE] Updated {filename} from section #{section_id}")
        else:
            print(f"[SCRAPE] Section #{section_id} boundary fallback...")

    print(f"[SCRAPE] Extracted {extracted_count}/{len(SECTION_MAP)} sections.")
    return extracted_count > 0


if __name__ == "__main__":
    success = fetch_and_extract_agropedia()
    if success:
        import sys
        backend_dir = os.path.dirname(os.path.dirname(__file__))
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        from rag.ingest import build_vector_db
        print("[SCRAPE] Rebuilding vector DB with updated website knowledge...")
        build_vector_db(force_rebuild=True)

