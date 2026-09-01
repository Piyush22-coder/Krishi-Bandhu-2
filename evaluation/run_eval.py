"""Evaluation harness for Krishi Bandhu V2.

Runs the full evaluation question set through the running backend and records
per-question retrieval + generation + latency metrics into results.json.
"""
import json
import os
import time
import urllib.request
import urllib.error

BASE = os.environ.get("EVAL_BASE", "http://127.0.0.1:8002")
OUT_DIR = os.path.join(os.path.dirname(__file__))


def post(path, payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            elapsed = time.time() - t0
            return json.loads(body), elapsed, resp.status
    except urllib.error.HTTPError as e:
        elapsed = time.time() - t0
        return {"http_error": e.code}, elapsed, e.code
    except Exception as e:
        elapsed = time.time() - t0
        return {"error": str(e)}, elapsed, 0


def expected_category_matches(metadata_sources, expected):
    """True if any retrieved source category matches the expected category."""
    if not expected:
        return None  # out-of-domain / ambiguous: no expected category
    for s in metadata_sources or []:
        src = (s.get("source") or "").lower()
        cat = (s.get("category") or "").lower()
        exp = expected.lower()
        if exp in src or exp in cat:
            return True
    return False


def main():
    with open(os.path.join(OUT_DIR, "questions.json"), encoding="utf-8") as f:
        data = json.load(f)
    questions = data["questions"]

    results = []
    for q in questions:
        payload = {"message": q["query"], "language": "auto", "session_id": "eval_baseline"}
        resp, elapsed, status = post("/api/chat", payload)

        retrieved_sources = resp.get("sources", [])
        match = expected_category_matches(retrieved_sources, q.get("category"))

        record = {
            "id": q["id"],
            "language": q["language"],
            "type": q["type"],
            "category": q.get("category"),
            "query": q["query"],
            "status": status,
            "latency_s": round(elapsed, 3),
            "intent": resp.get("intent"),
            "detected_lang": resp.get("detected_lang"),
            "llm": resp.get("llm"),
            "found_kb_match": resp.get("found_kb_match"),
            "retrieval_match": match,
            "retrieved_count": len(retrieved_sources),
            "sources": retrieved_sources,
            "answer": resp.get("answer", ""),
        }
        results.append(record)
        print(f"[{record['id']:>3}] {record['language']:<10} {record['type']:<12} "
              f"{record['intent']:<14} retr_match={str(record['retrieval_match']):<5} "
              f"llm={record['llm']:<6} {record['latency_s']:>6.1f}s")

    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": {"total": len(results)}, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {len(results)} results to evaluation/results.json")


if __name__ == "__main__":
    main()
