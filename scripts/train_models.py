
import pandas as pd
import joblib
import os
os.makedirs("models", exist_ok=True)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("dataset/complaints.csv")

df = df.dropna(subset=["text", "department", "urgency"])

X = df["text"].astype(str)

targets = {
    "department": df["department"],
    "urgency": df["urgency"]
}

for target_name, y in targets.items():

    print("\n" + "=" * 55)
    print(f"TRAINING {target_name.upper()} CLASSIFIER")
    print("=" * 55)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("features", FeatureUnion([
            (
                "word_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=15000,
                    sublinear_tf=True
                )
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=30000,
                    sublinear_tf=True
                )
            ),
        ])),
        (
            "classifier",
            LogisticRegression(
                C=2.0,
                max_iter=3000,
                random_state=42
            )
        )
    ])

    cv_scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        n_jobs=-1
    )

    print(
        "5-fold CV on training split — "
        f"accuracy: {cv_scores['test_accuracy'].mean() * 100:.2f}%, "
        f"macro-F1: {cv_scores['test_macro_f1'].mean() * 100:.2f}%"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel:", target_name)
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    labels = model.classes_

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=labels))

    filename = f"models/{target_name}_model.pkl"

    joblib.dump(model, filename)

    print("\nModel saved:", filename)

print("\nALL MODELS TRAINED SUCCESSFULLY!")
