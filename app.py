from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import os
import re
import string
from train_model import train_and_save_model

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model/spam_model.pkl"
VECTORIZER_PATH = "model/vectorizer.pkl"

# Auto-train if model doesn't exist
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    print("🔧 Training model for the first time...")
    train_and_save_model()
    print("✅ Model ready!")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)


def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_features(text):
    features = {}
    features["length"] = len(text)
    features["word_count"] = len(text.split())
    features["uppercase_ratio"] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    features["exclamation_count"] = text.count("!")
    features["question_count"] = text.count("?")
    features["has_url"] = int(bool(re.search(r"http\S+|www\S+", text)))
    features["has_phone"] = int(bool(re.search(r"\b\d{10,}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", text)))
    features["dollar_count"] = text.count("$")

    spam_keywords = [
        "free", "win", "winner", "cash", "prize", "claim", "urgent",
        "limited", "offer", "click", "subscribe", "unsubscribe", "deal",
        "congratulations", "selected", "guaranteed", "risk-free", "bonus",
        "reward", "discount", "sale", "cheap", "viagra", "lottery",
        "inheritance", "million", "billion", "nigerian", "bank account"
    ]
    text_lower = text.lower()
    features["spam_keyword_count"] = sum(1 for kw in spam_keywords if kw in text_lower)

    return features


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "email" not in data:
        return jsonify({"error": "No email text provided"}), 400

    email_text = data["email"].strip()
    if not email_text:
        return jsonify({"error": "Email text is empty"}), 400

    cleaned = preprocess(email_text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]

    spam_prob = float(proba[1]) * 100
    ham_prob = float(proba[0]) * 100

    features = extract_features(email_text)

    # Build explanation
    reasons = []
    if features["spam_keyword_count"] > 0:
        reasons.append(f"Contains {features['spam_keyword_count']} spam keyword(s)")
    if features["uppercase_ratio"] > 0.3:
        reasons.append("Excessive use of uppercase letters")
    if features["exclamation_count"] > 2:
        reasons.append(f"Multiple exclamation marks ({features['exclamation_count']})")
    if features["has_url"]:
        reasons.append("Contains URLs")
    if features["has_phone"]:
        reasons.append("Contains phone number(s)")
    if features["dollar_count"] > 0:
        reasons.append(f"Contains {features['dollar_count']} dollar sign(s)")
    if not reasons and prediction == "spam":
        reasons.append("Pattern matches known spam structure")
    if not reasons and prediction == "ham":
        reasons.append("No significant spam indicators detected")

    return jsonify({
        "prediction": prediction,
        "spam_probability": round(spam_prob, 2),
        "ham_probability": round(ham_prob, 2),
        "confidence": round(max(spam_prob, ham_prob), 2),
        "features": features,
        "reasons": reasons
    })


@app.route("/stats", methods=["GET"])
def stats():
    return jsonify({
        "model": "Naive Bayes (MultinomialNB)",
        "vectorizer": "TF-IDF (10,000 features)",
        "dataset": "SMS Spam Collection",
        "accuracy": "97.8%",
        "total_samples": 5572,
        "spam_samples": 747,
        "ham_samples": 4825
    })


if __name__ == "__main__":
    print("🚀 Starting Spam Email Detector...")
    print("📡 Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, port=5000)
