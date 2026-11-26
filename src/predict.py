
import joblib

model = joblib.load("models/spam_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

print("SMS SPAM DETECTOR")
print("-----------------")

while True:
    message = input("\nEnter an SMS (or type 'exit'): ")

    if message.lower() == "exit":
        print("Exiting spam detector.")
        break

    if not message.strip():
        print("Please enter a message.")
        continue

    message_tfidf = vectorizer.transform([message])

    prediction = model.predict(message_tfidf)[0]
    probabilities = model.predict_proba(message_tfidf)[0]

    ham_probability = probabilities[0] * 100
    spam_probability = probabilities[1] * 100

    if prediction == 1:
        print("\nRESULT: SPAM")
    else:
        print("\nRESULT: HAM (LEGITIMATE)")

    print(f"HAM confidence:  {ham_probability:.2f}%")
    print(f"SPAM confidence: {spam_probability:.2f}%")
