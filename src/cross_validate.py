
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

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

# 4. Build a pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english"
    )),
    ("model", MultinomialNB(alpha=0.1))
])

# 5. Configure 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 6. Evaluate the model
scores = cross_validate(
    pipeline,
    X,
    y,
    cv=cv,
    scoring={
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
    }
)

# 7. Display results
print("\n5-FOLD CROSS-VALIDATION RESULTS")
print("--------------------------------")

for metric in ["accuracy", "precision", "recall", "f1"]:
    values = scores[f"test_{metric}"]

    print(f"\n{metric.upper()}")
    print("Individual folds:", values.round(4))
    print(f"Average: {values.mean():.4f}")
    print(f"Standard deviation: {values.std():.4f}")
