
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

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

# 4. Split dataset (same split used during training)
X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Load trained model and vectorizer
model = joblib.load("models/spam_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# 6. Transform test data and predict
X_test_tfidf = vectorizer.transform(X_test)
y_pred = model.predict(X_test_tfidf)

# 7. Evaluation
print("CLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

cm = confusion_matrix(y_test, y_pred)

# 8. Create confusion matrix visualization
os.makedirs("reports", exist_ok=True)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.title("SMS Spam Classifier - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

# 9. Save visualization
plt.savefig("reports/confusion_matrix.png", dpi=300)

print("\nConfusion matrix saved to reports/confusion_matrix.png")

plt.show()

