import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
)

# 1. Load dataset
project_root = Path(__file__).resolve().parents[1]
dataset = project_root / "data/ml/ticket_priority_expanded.csv"

with dataset.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

X = [
    row["subject"].strip() + " " + row["description"].strip()
    for row in rows
]
y = [row["priority"].strip().lower() for row in rows]

print("Total tickets:", len(X))
print("Class distribution:", dict(Counter(y)))

if set(y) != {"low", "medium", "high"}:
    raise ValueError("Expected low, medium and high priorities")

# 2. Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42,
)

print("Training:", len(X_train))
print("Testing:", len(X_test))

# 3. Models to compare
models = {
    "DummyClassifier": DummyClassifier(
        strategy="most_frequent"
    ),
    "LogisticRegression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]),
    "LinearSVC": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LinearSVC(random_state=42)),
    ]),
}

# 4. Metrics
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score, average="macro", zero_division=0
    ),
    "recall": make_scorer(
        recall_score, average="macro", zero_division=0
    ),
    "f1": make_scorer(
        f1_score, average="macro", zero_division=0
    ),
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42,
)

# 5. Cross-validation comparison
results = {}

print("\\n=== MODEL COMPARISON (3-FOLD CV) ===")

for name, model in models.items():
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise",
    )

    results[name] = {
        metric: scores[f"test_{metric}"].mean()
        for metric in scoring
    }

    print(f"\\n{name}")
    for metric, value in results[name].items():
        print(f"{metric}: {value:.3f}")

# 6. Select best model using CV macro F1
best_name = max(
    results,
    key=lambda name: results[name]["f1"]
)

best_model = models[best_name]
best_model.fit(X_train, y_train)

# 7. Evaluate on held-out test data
predictions = best_model.predict(X_test)

print("\\n=== FINAL TEST EVALUATION ===")
print("Selected model:", best_name)
print("Test accuracy:", round(
    accuracy_score(y_test, predictions), 3
))

print("\\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=["low", "medium", "high"],
    zero_division=0,
))

print("\\nModel comparison completed!")

# 8. Analyze incorrect predictions

print("\\n=== TEST TICKET ERROR ANALYSIS ===")

for i, (ticket, actual, predicted) in enumerate(
    zip(X_test, y_test, predictions),
    start=1
):
    result = "CORRECT" if actual == predicted else "WRONG"

    print(f"\\nTicket {i}: {result}")
    print(f"Text: {ticket}")
    print(f"Actual priority: {actual}")
    print(f"Predicted priority: {predicted}")