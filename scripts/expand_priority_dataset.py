import csv
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "data/ml/ticket_priority.csv"
output = root / "data/ml/ticket_priority_expanded.csv"

# Manually labeled synthetic examples.
# Format: priority, subject, description
examples = [
    # HIGH: Widespread outages, security incidents, major impact
    ("high", "Regional platform outage", "Customers in three regions cannot access the service"),
    ("high", "Possible credential compromise", "Attackers are actively signing in to multiple customer accounts"),
    ("high", "Card payments failing globally", "Payment gateway rejects transactions for every customer"),
    ("high", "Production data leak", "Sensitive customer records were exposed by a public endpoint"),
    ("high", "Authentication system offline", "All staff and customers are locked out"),
    ("high", "Order processing stopped", "No orders are being processed across the marketplace"),
    ("high", "Critical database corruption", "Production records are corrupted and the service is unavailable"),
    ("high", "Ransomware alert", "Several production servers are showing ransomware activity"),
    ("high", "Major API latency incident", "Core API timeouts impact nearly all customers"),
    ("high", "Checkout transactions broken", "Customers cannot purchase products on any device"),
    ("high", "Admin permissions exposed", "Unauthorized users can access other customers private data"),
    ("high", "Full service outage after release", "A new deployment brought down the entire platform"),

    # MEDIUM: Individual functional problems without widespread impact
    ("medium", "Single user payment issue", "One customer payment keeps failing while others can pay"),
    ("medium", "Refund status not updated", "A customer refund is still marked pending after approval"),
    ("medium", "Invoice tax calculated incorrectly", "This month invoice shows the wrong tax amount"),
    ("medium", "Unable to edit shipping address", "A customer cannot update delivery information before dispatch"),
    ("medium", "Attachment validation error", "One customer receives an error uploading a PDF file"),
    ("medium", "Account profile not saving", "A customer cannot save changes to their phone number"),
    ("medium", "Ticket escalation not working", "A support ticket cannot be escalated through the dashboard"),
    ("medium", "Order tracking missing", "My order tracking page shows no recent shipment updates"),
    ("medium", "Notifications delayed", "Support confirmation emails arrive several hours late"),
    ("medium", "Search returns outdated results", "Dashboard search shows data from last week"),
    ("medium", "Mobile app crashes on one screen", "The app closes when a customer opens order details"),
    ("medium", "Slow report generation", "An account report takes several minutes to download"),

    # LOW: How-to questions, preferences, and feature suggestions
    ("low", "Where is account settings", "I need instructions to open my account settings page"),
    ("low", "Change preferred currency", "How can I choose the currency displayed in the app"),
    ("low", "Request additional dashboard colors", "Please provide more theme colors in a future release"),
    ("low", "Export support tickets guide", "Where is the help article for downloading ticket history"),
    ("low", "Update notification frequency", "How do I receive a weekly digest instead of daily email"),
    ("low", "Add keyboard shortcut", "A shortcut for opening the help page would be useful"),
    ("low", "Find billing FAQ", "Where can I read the billing frequently asked questions"),
    ("low", "Change timezone display", "How do I set the timezone in my account preferences"),
    ("low", "Learn how tags work", "Can you explain how to tag a support ticket"),
    ("low", "New language suggestion", "Please consider adding Spanish interface translations"),
    ("low", "Configure avatar icon", "Where can I select a different avatar image"),
    ("low", "Request tutorial videos", "Please publish short walkthrough videos for beginners"),
]

with source.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

for priority, subject, description in examples:
    rows.append({
        "subject": subject,
        "description": description,
        "priority": priority,
    })

keys = [
    (r["subject"].strip() + " " + r["description"].strip()).lower()
    for r in rows
]

if len(keys) != len(set(keys)):
    raise ValueError("Duplicate ticket text found")

if output.exists():
    raise FileExistsError(f"File already exists: {output}")

with output.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["subject", "description", "priority"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("Expanded dataset saved:", output)
print("Total tickets:", len(rows))
print("Class distribution:", dict(Counter(r["priority"] for r in rows)))