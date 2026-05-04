"""
train_model.py
Trains a Naive Bayes spam classifier and saves it to disk.
Uses the built-in SMS Spam Collection dataset via sklearn's fetch mechanism
or a hardcoded sample dataset if internet is unavailable.
"""

import pickle
import os
import re
import string
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

os.makedirs("model", exist_ok=True)

# ── Expanded embedded dataset (ham + spam) ─────────────────────────────────
EMBEDDED_DATA = [
    # HAM
    ("ham", "Hey, are you free this weekend? We should catch up over coffee."),
    ("ham", "Can you please send me the report by end of day?"),
    ("ham", "Meeting at 3pm today in conference room B. Please confirm."),
    ("ham", "Happy birthday! Hope you have a wonderful day."),
    ("ham", "I will be late to the office today, stuck in traffic."),
    ("ham", "Thanks for your help yesterday, really appreciated it."),
    ("ham", "Can we reschedule our call to tomorrow morning?"),
    ("ham", "The project deadline has been moved to next Friday."),
    ("ham", "Please review the attached document and share feedback."),
    ("ham", "I have sent you the files you requested."),
    ("ham", "Are you coming to the team lunch today?"),
    ("ham", "Let me know if you need any help with the assignment."),
    ("ham", "Flight confirmed for Monday. Departure at 6am."),
    ("ham", "Your package has been shipped and will arrive by Thursday."),
    ("ham", "I am studying for the final exams next week."),
    ("ham", "The library closes at 9pm on weekdays."),
    ("ham", "Good morning! Have a great day at work."),
    ("ham", "Dinner is ready, come home soon."),
    ("ham", "The professor postponed the lecture to next Monday."),
    ("ham", "Can you pick up some groceries on your way home?"),
    ("ham", "See you at the gym at 7pm tonight."),
    ("ham", "The wifi password is written on the router."),
    ("ham", "My laptop battery is low, need to find a charger."),
    ("ham", "Please call me when you get this message."),
    ("ham", "The new semester starts on the 15th of next month."),
    ("ham", "I finished the assignment, will submit it tonight."),
    ("ham", "The bus is delayed by 20 minutes."),
    ("ham", "Happy anniversary! Looking forward to celebrating with you."),
    ("ham", "The doctor appointment is confirmed for Wednesday at 2pm."),
    ("ham", "Could you forward me that email from last week?"),
    # SPAM
    ("spam", "CONGRATULATIONS! You have been selected as a WINNER! Claim your $1000 prize NOW!"),
    ("spam", "FREE iPhone 15 Pro! Click here to claim your reward before it expires!"),
    ("spam", "Urgent: Your bank account has been compromised. Verify now at http://fake-bank.com"),
    ("spam", "You have won a MILLION DOLLAR lottery! Send your details to claim."),
    ("spam", "Hot singles in your area! Click here to meet them tonight! FREE signup!"),
    ("spam", "Make $5000 a week working from home! No experience needed! Limited offer!"),
    ("spam", "CHEAP Viagra available online! No prescription needed! Order now!"),
    ("spam", "Nigerian Prince: I need your help transferring $10 million. You get 30%!"),
    ("spam", "Your subscription is expiring! Click here IMMEDIATELY to renew or lose access!"),
    ("spam", "Win a FREE vacation to Bahamas! You have been specially selected!"),
    ("spam", "FINAL NOTICE: Your account will be suspended. Login NOW to avoid termination!"),
    ("spam", "Earn $500 daily with our guaranteed trading system! Risk-free investment!"),
    ("spam", "Lose 30 pounds in 30 days with this one weird trick! Doctors hate it!"),
    ("spam", "ALERT: Suspicious login detected. Verify your identity at http://secure-login.xyz"),
    ("spam", "You are our 1,000,000th visitor! You won! Click to claim your prize!!!"),
    ("spam", "Exclusive offer just for you! Buy 1 get 10 FREE! Limited time only!"),
    ("spam", "Your PayPal account has been limited! Click here to restore access."),
    ("spam", "Hot deal! Rolex watches for $50! 90% discount today only! Click now!"),
    ("spam", "URGENT: IRS notice. You owe back taxes. Call 1-800-FAKE now or face arrest!"),
    ("spam", "FREE gift card worth $500! Just complete a short survey. No purchase necessary!"),
    ("spam", "Double your Bitcoin in 24 hours! Guaranteed returns! Act now!!!"),
    ("spam", "Your computer has a virus! Call Microsoft support NOW at this number!"),
    ("spam", "Congratulations you are selected for our exclusive bonus reward program!"),
    ("spam", "Apply for a loan with bad credit! 100% approval guaranteed! Click here!"),
    ("spam", "Work from home and earn $10,000 monthly! No skills required! Join free!"),
    ("spam", "WINNER WINNER WINNER! You have been chosen for a cash prize of $50,000!"),
    ("spam", "Discounted prescription drugs available without a prescription. Order online!"),
    ("spam", "Your inheritance of $2.5 million is waiting! Contact us to claim!"),
    ("spam", "Click here now for your free bonus! Offer expires in 10 minutes!"),
    ("spam", "Exclusive VIP membership free for life! Limited spots available! Act now!"),
]


def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset():
    """Try to load the SMS Spam Collection dataset, fall back to embedded data."""
    try:
        import urllib.request
        url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
        print("  Downloading SMS Spam Collection dataset...")
        req = urllib.request.urlopen(url, timeout=10)
        lines = req.read().decode("utf-8").strip().split("\n")
        labels, texts = [], []
        for line in lines[1:]:
            parts = line.split("\t", 1)
            if len(parts) == 2:
                labels.append(parts[0].strip())
                texts.append(parts[1].strip())
        print(f"  Downloaded {len(texts)} samples.")
        return labels, texts
    except Exception:
        print("  Could not download dataset, using embedded dataset.")
        labels = [d[0] for d in EMBEDDED_DATA]
        texts = [d[1] for d in EMBEDDED_DATA]
        return labels, texts


def train_and_save_model():
    print("Loading dataset...")
    labels, texts = load_dataset()

    print("Preprocessing text...")
    cleaned = [preprocess(t) for t in texts]

    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1
    )
    X = vectorizer.fit_transform(cleaned)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Naive Bayes model...")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Model Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    with open("model/spam_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("💾 Model saved to model/spam_model.pkl")
    print("💾 Vectorizer saved to model/vectorizer.pkl")


if __name__ == "__main__":
    train_and_save_model()
