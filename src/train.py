
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Load dataset
df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

print("Original dataset:", len(df))

# 2. Remove duplicate records
df = df.drop_duplicates().copy()

print("After removing duplicates:", len(df))

# 3. Convert labels into numerical values
# ham = 0, spam = 1
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# 4. Separate features and target
X = df["message"]
y = df["label"]

# 5. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDATA SPLITTING")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 6. Convert text into numerical features using TF-IDF
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)

# Only transform test data using the vocabulary learned from training
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF VECTORIZATION")
print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")


from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib
import os

# 7. Train the Naive Bayes model
model = MultinomialNB(alpha=0.1)

model.fit(X_train_tfidf, y_train)

print("\nMODEL TRAINING COMPLETED!")

# 8. Make predictions
y_pred = model.predict(X_test_tfidf)

# 9. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(f"{accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

# 10. Confusion matrix
print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

# 11. Save trained model and vectorizer
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/spam_classifier.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nMODEL AND VECTORIZER SAVED SUCCESSFULLY!")

