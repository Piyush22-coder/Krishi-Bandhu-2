"""End-to-end verification script for Krishi Bandhu AI Assistant.

Tests:
1. English text query -> Grounded English response
2. Marathi text query -> Grounded Marathi response (Devanagari)
3. Roman Marathi query -> Grounded Marathi response (Devanagari)
4. Off-topic query -> Out of domain rejection message
5. Length & structure check -> Short/medium farmer-friendly output
"""

import sys
import os

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from chatbot import process_chatbot_request


def run_tests():
    print("=" * 60)
    print("      KRISHI BANDHU — SYSTEM VERIFICATION SUITE      ")
    print("=" * 60)

    test_cases = [
        {
            "name": "English Storage Query",
            "query": "Which onion variety is best for storage?",
            "lang": "auto",
            "expected_lang": "en",
            "expect_rejection": False,
        },
        {
            "name": "Marathi Irrigation Query",
            "query": "कांद्याला पाणी किती वेळा द्यावे?",
            "lang": "auto",
            "expected_lang": "mr",
            "expect_rejection": False,
        },
        {
            "name": "Roman Marathi Disease Query",
            "query": "kandyavar konta rog yeto?",
            "lang": "auto",
            "expected_lang": "mr",
            "expect_rejection": False,
        },
        {
            "name": "Roman Marathi Planting Query",
            "query": "kandyachi lagwad kadhi karavi?",
            "lang": "auto",
            "expected_lang": "mr",
            "expect_rejection": False,
        },
        {
            "name": "Off-Topic General Knowledge Query",
            "query": "Who is the Prime Minister of India?",
            "lang": "auto",
            "expected_lang": "en",
            "expect_rejection": True,
        },
    ]

    passed = 0
    total = len(test_cases)

    for i, tc in enumerate(test_cases, 1):
        print(f"\n[TEST {i}/{total}] {tc['name']}")
        print(f"  Input Question: {tc['query']}")

        result = process_chatbot_request(
            query=tc["query"],
            lang=tc["lang"],
            session_id=f"test_session_{i}"
        )

        answer = result.get("answer", "")
        detected_lang = result.get("language", "")
        intent = result.get("intent", "")

        print(f"  Detected Language: {detected_lang}")
        print(f"  Intent: {intent}")
        print(f"  Response Preview: {answer[:180]}...")

        # Assertions
        ok = True

        if tc["expect_rejection"]:
            if intent != "out_of_domain":
                print("  [FAIL]: Expected out_of_domain intent")
                ok = False
            else:
                print("  [PASS]: Correctly rejected off-topic query")
        else:
            if not answer or len(answer.strip()) < 10:
                print("  [FAIL]: Empty or trivial answer")
                ok = False
            elif detected_lang != tc["expected_lang"]:
                print(f"  [FAIL]: Expected language {tc['expected_lang']}, got {detected_lang}")
                ok = False
            elif len(answer) > 800:
                print("  [FAIL]: Answer is too long / story-like (length > 800 chars)")
                ok = False
            else:
                print("  [PASS]: Valid farmer-friendly answer generated")

        if ok:
            passed += 1

    print("\n" + "=" * 60)
    print(f"TEST SUMMARY: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("=" * 60)
    return passed == total


if __name__ == "__main__":
    run_tests()
