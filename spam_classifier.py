import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ✅ Load existing model if already trained
if os.path.exists("spam_model.pkl") and os.path.exists("vectorizer.pkl"):
    print("Loading saved model...")
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")

else:
    print("Training model...")

    # Load dataset
    try:
        data = pd.read_csv("spam.csv", sep='\t', names=['label', 'message'])
        if data['label'].isnull().sum() > 0:
            raise ValueError
    except:
        data = pd.read_csv("spam.csv", encoding='latin-1', usecols=[0, 1])
        data.columns = ['label', 'message']

    data['label'] = data['label'].map({'ham': 0, 'spam': 1})
    data.dropna(inplace=True)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        data['message'], data['label'], test_size=0.2, random_state=42, stratify=data['label']
    )

    # Vectorize
    vectorizer = TfidfVectorizer(ngram_range=(1, 3), stop_words='english', max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train
    model = LogisticRegression(max_iter=2000, class_weight='balanced')
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
    print(confusion_matrix(y_test, y_pred))

    # ✅ Save model
    joblib.dump(model, "spam_model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("Model saved!")

# Predict
def predict_message(msg, threshold=0.4):
    if not msg.strip():
        print("Please enter a valid message.")
        return

    vec = vectorizer.transform([msg])
    prob = model.predict_proba(vec)[0]
    spam_prob = prob[1]
    label = "Spam" if spam_prob > threshold else "Not Spam"
    confidence = spam_prob if label == "Spam" else 1 - spam_prob

    print(f"\nMessage   : {msg}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence*100:.2f}%")
    print(f"Spam prob : {spam_prob*100:.2f}%")

# Loop
while True:
    try:
        msg = input("\nEnter a message (or 'exit'): ").strip()
        if msg.lower() == 'exit':
            print("Goodbye!")
            break
        if not msg:
            print("Empty input, try again.")
            continue
        predict_message(msg)
    except KeyboardInterrupt:
        print("\nInterrupted. Goodbye!")
        break