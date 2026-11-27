import json
import re
from urllib.request import Request, urlopen

API_URL = "http://127.0.0.1:8001/rag/ask"

TEST_CASES = [
    {
        "name": "Refund within 7 days",
        "question": "Can I get a refund after five days?",
        "expected_terms": ["7 day", "transaction reference"],
    },
    {
        "name": "Refund after 7 days",
        "question": "I purchased my subscription 10 days ago. Am I guaranteed a refund?",
        "expected_terms": ["7 day", "not guaranteed", "outside"],
    },
]


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower())


def evaluate(case):
    payload = json.dumps({
        "question": case["question"],
        "top_k": 2,
    }).encode("utf-8")

    request = Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=120) as response:
        result = json.load(response)

    answer = result.get("answer", "")
    sources = result.get("sources", [])
    normalized_answer = normalize(answer)

    terms_present = all(
        term in normalized_answer
        for term in case["expected_terms"]
    )

    has_citations = bool(
        re.search(r"\[S\d+\]", answer)
    )

    has_sources = len(sources) > 0

    has_policy_evidence = any(
        "7 day" in normalize(source.get("content", ""))
        for source in sources
    )

    passed = (
        terms_present
        and has_citations
        and has_sources
        and has_policy_evidence
    )

    print(f"\nTest: {case['name']}")
    print(f"Policy terms found: {terms_present}")
    print(f"Citations present: {has_citations}")
    print(f"Sources returned: {has_sources}")
    print(f"Policy evidence found: {has_policy_evidence}")
    print(f"Result: {'PASS' if passed else 'FAIL'}")

    return passed


def main():
    passed = 0

    for case in TEST_CASES:
        try:
            if evaluate(case):
                passed += 1
        except Exception as exc:
            print(f"ERROR in {case['name']}: {exc}")

    total = len(TEST_CASES)

    print(f"\nFinal score: {passed}/{total}")

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()