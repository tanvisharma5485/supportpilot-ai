import json
from pathlib import Path
from urllib.request import Request, urlopen

API_URL = "http://127.0.0.1:8001/knowledge/search"
TOP_K = 3

# Ground-truth document labels defined before running retrieval
TEST_CASES = [
    # Billing
    ("Where can I download my invoices?", "billing_policy.txt"),
    ("What should I include when reporting an incorrect invoice tax amount?", "billing_policy.txt"),
    ("Who reviews disputed charges and payment receipts?", "billing_policy.txt"),

    # Account security
    ("How can I recover a forgotten account password?", "account_security_policy.txt"),
    ("What should I do if somebody logs into my account without permission?", "account_security_policy.txt"),
    ("Can support agents ask for my one-time verification code?", "account_security_policy.txt"),

    # Ticket escalation
    ("Who handles a critical outage affecting all customers?", "ticket_escalation_policy.txt"),
    ("How should production-wide failures be prioritized?", "ticket_escalation_policy.txt"),
    ("How can I track progress on my support case?", "ticket_escalation_policy.txt"),

    # Subscription management
    ("Where do I find my current subscription plan?", "subscription_management_policy.txt"),
    ("How can I stop my next automatic renewal?", "subscription_management_policy.txt"),
    ("Who should I contact if my plan change is not reflected?", "subscription_management_policy.txt"),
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


def main():
    rows = []

    for question, expected in TEST_CASES:
        results = search(question)

        # top_k refers to retrieved CHUNKS, not distinct documents
        retrieved = [item["filename"] for item in results]

        relevant_ranks = [
            i for i, filename in enumerate(retrieved, start=1)
            if filename == expected
        ]

        first_rank = min(relevant_ranks) if relevant_ranks else None

        hit1 = int(first_rank == 1)
        hit3 = int(first_rank is not None)
        recall3 = float(hit3)  # One relevant document per case
        rr3 = 1 / first_rank if first_rank is not None else 0.0

        row = {
            "question": question,
            "expected_document": expected,
            "retrieved_documents": retrieved,
            "hit_at_1": hit1,
            "hit_at_3": hit3,
            "recall_at_3": recall3,
            "reciprocal_rank_at_3": rr3,
        }
        rows.append(row)

        print("\nQuestion:", question)
        print("Expected:", expected)
        print("Retrieved:", retrieved)
        print("Hit@1:", hit1)
        print("Hit@3:", hit3)
        print("Recall@3:", recall3)
        print("RR@3:", round(rr3, 3))

    summary = {
        "questions": len(rows),
        "hit_at_1": sum(r["hit_at_1"] for r in rows) / len(rows),
        "hit_at_3": sum(r["hit_at_3"] for r in rows) / len(rows),
        "recall_at_3": sum(r["recall_at_3"] for r in rows) / len(rows),
        "mrr_at_3": sum(r["reciprocal_rank_at_3"] for r in rows) / len(rows),
    }

    print("\n=== EXPANDED RETRIEVAL EVALUATION ===")
    for key, value in summary.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")

    output = Path("reports/retrieval_evaluation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2),
        encoding="utf-8",
    )
    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()