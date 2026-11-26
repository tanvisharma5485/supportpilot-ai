import csv
from collections import Counter
from pathlib import Path

import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# Step 1: Load ticket dataset
dataset_path = Path("data/ml/ticket_priority.csv")

with dataset_path.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("Dataset is empty. Add ticket records first.")

# Step 2: Prepare input text and labels
X = [
    row["subject"].strip() + " " + row["description"].strip()
    for row in rows
]

y = [row["priority"].strip().lower() for row in rows]

counts = Counter(y)
print("Total tickets:", len(rows))
print("Class distribution:", dict(counts))

if set(counts) != {"low", "medium", "high"}:
    raise ValueError("Dataset must contain low, medium and high.")

if min(counts.values()) < 2:
    raise ValueError("Each priority needs at least 2 examples.")

# Step 3: Split data (75% training, 25% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Step 4: Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Step 5: Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

# Step 6: Evaluate model
predictions = model.predict(X_test)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_test)

print(
    "Baseline accuracy:",
    round(accuracy_score(y_test, baseline_predictions), 3)
)

print(
    "Model accuracy:",
    round(accuracy_score(y_test, predictions), 3)
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Step 7: Test a sample customer ticket
sample_ticket = [
    "Our entire production application is down"
]

predicted_priority = model.predict(sample_ticket)[0]
print("\nSample ticket:", sample_ticket[0])
print("Predicted priority:", predicted_priority)

# Step 8: Save trained model
model_path = Path("models/ticket_priority_model.joblib")
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_path)

print("\nModel saved to:", model_path)