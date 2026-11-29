import json
from urllib.request import Request, urlopen

API_URL = "http://127.0.0.1:8001/knowledge/search"
TOP_K = 3

# Ground truth based on the content of existing documents.
# These 4 questions have already been manually inspected.
DEV_CASES = [
    {
        "question": "Can I get a refund after 10 days?",
        "relevant": ["refund_policy.txt", "refund_policy_test.txt"],
    },
    {
        "question": "What information is required for a refund?",
        "relevant": ["refund_policy.txt", "refund_policy_test.txt"],
    },
    {
        "question": "How does SupportPilot use AWS Bedrock and pgvector?",
        "relevant": ["supportpilot_live_test.txt", "supportpilot_final_test.txt"],
    },
    {
        "question": "How can customers create support tickets?",
        "relevant": ["supportpilot_live_test.txt"],
    },
]

# Additional questions, not yet evaluated against search results.
NEW_CASES = [
    {
        "question": "Who should verify a charge if my subscription is still inactive?",
        "relevant": ["refund_policy.txt", "refund_policy_test.txt"],
    },
    {
        "question": "Should I share my password or payment card information with support?",
        "relevant": ["refund_policy.txt", "refund_policy_test.txt"],
    },
    {
        "question": "Which technologies store and retrieve the knowledge embeddings?",
        "relevant": ["supportpilot_live_test.txt", "supportpilot_final_test.txt"],
    },
    {
        "question": "Does SupportPilot use LangGraph?",
        "relevant": ["supportpilot_final_test.txt"],
    },
]


def search(question):
    payload = json.dumps({
        "query": question,
        "top_k": TOP_K,
    }).encode("utf-8")

    request = Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=120) as response:
        return json.load(response)


def evaluate_case(case):
    results = search(case["question"])

    # Search returns chunks; the same document may appear twice.
    # Preserve ranking while removing repeated document filenames.
    ranked_documents = list(dict.fromkeys(
        row["filename"] for row in results
    ))

    relevant = set(case["relevant"])
    retrieved = ranked_documents[:TOP_K]

    matching = relevant.intersection(retrieved)

    hit_at_1 = int(
        bool(retrieved) and retrieved[0] in relevant
    )

    hit_at_3 = int(bool(matching))

    recall_at_3 = len(matching) / len(relevant)

    reciprocal_rank = 0.0
    for rank, filename in enumerate(retrieved, start=1):
        if filename in relevant:
            reciprocal_rank = 1.0 / rank
            break

    print("\nQUESTION:", case["question"])
    print("Expected documents:", sorted(relevant))
    print("Retrieved documents:", retrieved)
    print("Hit@1:", hit_at_1)
    print("Hit@3:", hit_at_3)
    print("Recall@3:", round(recall_at_3, 3))
    print("Reciprocal Rank@3:", round(reciprocal_rank, 3))

    return {
        "hit1": hit_at_1,
        "hit3": hit_at_3,
        "recall3": recall_at_3,
        "rr3": reciprocal_rank,
    }


def evaluate_group(name, cases):
    print(f"\n=== {name} ===")

    scores = [evaluate_case(case) for case in cases]

    print(f"\n=== {name} SUMMARY ===")

    for key, label in [
        ("hit1", "Hit@1"),
        ("hit3", "Hit@3"),
        ("recall3", "Recall@3"),
        ("rr3", "MRR@3"),
    ]:
        average = sum(s[key] for s in scores) / len(scores)
        print(f"{label}: {average:.3f}")


if __name__ == "__main__":
    evaluate_group("DEVELOPMENT QUESTIONS", DEV_CASES)
    evaluate_group("ADDITIONAL QUESTIONS", NEW_CASES)