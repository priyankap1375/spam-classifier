# 📩 SMS Spam Classifier

A machine learning project that classifies SMS messages as **Spam** or **Ham (Not Spam)** using TF-IDF vectorization and Logistic Regression.

---

## 📌 Overview

This project builds a text classification pipeline that:
- Converts raw SMS text into numerical features using TF-IDF
- Trains a Logistic Regression model on labeled spam/ham data
- Predicts whether any new message is spam or not, with a confidence score
- Handles class imbalance common in spam datasets

---

## 🗂️ Project Structure

```
spam-classifier/
│── spam.csv          # Dataset (SMS Spam Collection)
│── spam_classifier.py  # Main script
│── requirements.txt  # Dependencies
│── README.md         # Project documentation
```

---

## 📦 Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/spam-classifier.git
cd spam-classifier
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add the dataset**

Download the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place `spam.csv` in the project root.

---

## 🚀 Usage

**Run the classifier:**
```bash
python spam_classifier.py
```

You will see the model accuracy and evaluation report, followed by an interactive prompt:
```
Accuracy: 0.98

              precision    recall  f1-score
Ham               0.99      0.99      0.99
Spam              0.95      0.93      0.94

Enter a message (or 'exit'): Congratulations! You have won a $1000 gift card!

Message   : Congratulations! You have won a $1000 gift card!
Prediction: Spam
Confidence: 96.23%
Spam prob : 96.23%
```

---

## ⚙️ How It Works

### 1. Data Loading
The SMS Spam Collection dataset is loaded and labels are mapped:
- `ham` → `0` (legitimate)
- `spam` → `1` (spam)

### 2. Text Vectorization (TF-IDF)
Raw text is converted to numerical vectors using **TF-IDF (Term Frequency-Inverse Document Frequency)** with:
- `ngram_range=(1, 3)` — captures unigrams, bigrams, and trigrams
- `stop_words='english'` — removes common words like "the", "is"
- `max_features=5000` — limits vocabulary size

### 3. Model Training
A **Logistic Regression** model is trained with:
- `class_weight='balanced'` — handles the imbalanced dataset (~87% ham, ~13% spam)
- `max_iter=2000` — ensures convergence

### 4. Evaluation
Model is evaluated using:
- Accuracy
- Precision, Recall, F1-Score (via classification report)
- Confusion Matrix

### 5. Prediction
New messages are classified with a tunable threshold (default: `0.4`):
- A rule-based whitelist handles edge cases like OTP messages
- Confidence is reported relative to the predicted label

---

## 🧪 Example Test Messages

| Message | Expected |
|---|---|
| "Congratulations! You've won a $1000 gift card!" | Spam |
| "URGENT: Your account has been compromised." | Spam |
| "Hey, are we still on for lunch tomorrow?" | Ham |
| "Your OTP for login is 482910. Valid for 10 minutes." | Ham |
| "Click here to claim your free prize now!!!" | Spam |

---

## ⚠️ Limitations

- **No semantic understanding** — TF-IDF is bag-of-words based, so context is not captured
- **Edge cases** — messages that share vocabulary with both spam and ham (e.g. OTP messages) may have low confidence
- **Language** — trained only on English SMS data

---

## 🔮 Future Improvements

- Use a transformer model (e.g. `distilbert-base-uncased`) for semantic understanding
- Add a feedback loop to retrain on misclassified messages
- Save and load model using `joblib` to avoid retraining every run
- Build a simple web UI using Flask or Streamlit

---

## 💾 Save & Load Model

```python
import joblib

# Save
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# Load
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
```

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).