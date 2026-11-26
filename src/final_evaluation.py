
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# 2. Remove duplicates
df = df.drop_duplicates().copy()

# 3. Convert labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

X = df["message"]
y = df["label"]

# 4. Separate development and final test data
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Build the selected model pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english"
    )),
    ("model", MultinomialNB(alpha=0.1))
])

# 6. Cross-validation on development data
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = cross_validate(
    pipeline,
    X_dev,
    y_dev,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"]
)

print("\nDEVELOPMENT DATA - CROSS VALIDATION")
print("-----------------------------------")

for metric in ["accuracy", "precision", "recall", "f1"]:
    scores = cv_results[f"test_{metric}"]
    print(
        f"{metric.upper()}: "
        f"{scores.mean():.4f} "
        f"(+/- {scores.std():.4f})"
    )

# 7. Train final model on all development data
pipeline.fit(X_dev, y_dev)

# 8. Evaluate once on untouched test data
y_pred = pipeline.predict(X_test)

print("\nFINAL TEST SET RESULTS")
print("----------------------")

print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save final model and vectorizer
os.makedirs("models", exist_ok=True)

joblib.dump(
    pipeline.named_steps["model"],
    "models/spam_classifier.pkl"
)

joblib.dump(
    pipeline.named_steps["tfidf"],
    "models/tfidf_vectorizer.pkl"
)

print("\nFINAL MODEL SAVED SUCCESSFULLY!")
