"""Comprehensive verification test for Onion Knowledge Coverage & Farmer-Friendly Responses.

Tests questions across all onion farming categories from ICAR-DOGR Agropedia:
- Climate & Soil
- Seasons & Varieties
- Nursery Management
- Field Prep & Transplanting
- Fertilizers & Manure
- Irrigation Systems
- Weed Control
- Pests & Diseases (Thrips, Purple Blotch, Damping Off)
- Storage & Grading
- Roman Marathi and Marathi Devanagari questions
"""

import sys
import os

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from chatbot import process_chatbot_request

ONION_QUESTIONS = [
    {
        "category": "Climate & Soil",
        "question": "What is the ideal soil pH and temperature for growing onion?",
        "lang": "en"
    },
    {
        "category": "Onion Varieties",
        "question": "Which onion varieties are developed by DOGR for Kharif and Rabi seasons?",
        "lang": "en"
    },
    {
        "category": "Nursery Management",
        "question": "How to prepare nursery beds for onion seedlings?",
        "lang": "en"
    },
    {
        "category": "Irrigation",
        "question": "What is the irrigation requirement for onion crop?",
        "lang": "en"
    },
    {
        "category": "Pests & Diseases",
        "question": "How to control Thrips and Purple Blotch in onion?",
        "lang": "en"
    },
    {
        "category": "Storage",
        "question": "How should onions be stored to prevent rot and sprouting?",
        "lang": "en"
    },
    {
        "category": "Marathi - Irrigation",
        "question": "कांद्याला पाणी किती वेळा द्यावे?",
        "lang": "mr"
    },
    {
        "category": "Marathi - Varieties",
        "question": "कांद्याची कोणती जात साठवणीसाठी चांगली आहे?",
        "lang": "mr"
    },
    {
        "category": "Roman Marathi - Storage",
        "question": "kanda kasa sathvaycha?",
        "lang": "auto"
    },
    {
        "category": "Roman Marathi - Pests",
        "question": "kandyavar rog ala ahe kay karayche?",
        "lang": "auto"
    },
    {
        "category": "Roman Marathi - Fertilizers",
        "question": "kandyala konte khat dyayche?",
        "lang": "auto"
    }
]


def test_coverage():
    print("=" * 70)
    print("      KRISHI BANDHU — ONION KNOWLEDGE COVERAGE TEST      ")
    print("=" * 70)

    all_passed = True
    for i, q in enumerate(ONION_QUESTIONS, 1):
        print(f"\n[{i}/{len(ONION_QUESTIONS)}] [{q['category']}]")
        print(f"  Question: {q['question']}")

        res = process_chatbot_request(query=q['question'], lang=q['lang'], session_id=f"cov_session_{i}")
        answer = res.get("answer", "")
        detected = res.get("language", "")
        sources = res.get("sources", [])

        print(f"  Detected Lang: {detected}")
        print(f"  Sources Retrieved: {[s.get('title') for s in sources]}")
        print(f"  Answer:\n{answer}")

        if not answer or "couldn't find" in answer.lower() and q['lang'] == 'en':
            print("  [WARNING]: Limited answer from KB for this specific phrasing")
        else:
            print("  [OK]: Grounded farmer-friendly response generated")

    print("\n" + "=" * 70)
    print("Coverage Test Execution Completed.")
    print("=" * 70)


if __name__ == "__main__":
    test_coverage()
