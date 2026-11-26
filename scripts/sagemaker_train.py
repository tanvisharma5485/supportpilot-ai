import csv
import os
from collections import Counter
from pathlib import Path

import joblib

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main():
    # SageMaker provides these folders during training.
    train_dir = Path(
        os.environ.get("SM_CHANNEL_TRAIN", "data/ml")
    )
    model_dir = Path(
        os.environ.get("SM_MODEL_DIR", "models/sagemaker-test")
    )

    csv_path = train_dir / "ticket_priority.csv"

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("Training dataset is empty")

    X = [
        row["subject"].strip() + " " +
        row["description"].strip()
        for row in rows
    ]

    y = [
        row["priority"].strip().lower()
        for row in rows
    ]

    print("Total tickets:", len(rows))
    print("Class distribution:", dict(Counter(y)))

    if set(y) != {"low", "medium", "high"}:
        raise ValueError("Three priority classes are required")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    print("Baseline accuracy:", accuracy_score(
        y_test, baseline.predict(X_test)
    ))
    print("Model accuracy:", accuracy_score(
        y_test, predictions
    ))

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    model_dir.mkdir(parents=True, exist_ok=True)

    output_path = model_dir / "model.joblib"
    joblib.dump(model, output_path)

    print("Training completed successfully")
    print("Model saved:", output_path)


if __name__ == "__main__":
    main()