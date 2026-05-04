# SpamGuard — Email Spam Detector
### College Submission Project | Python + Flask + scikit-learn + HTML/CSS/JS

---

## 📁 Project Structure

```
spam-detector/
├── app.py               ← Flask backend (main server)
├── train_model.py       ← Model training script
├── requirements.txt     ← Python dependencies
├── model/               ← Auto-created folder for saved model
│   ├── spam_model.pkl   ← Trained Naive Bayes model (auto-generated)
│   └── vectorizer.pkl   ← TF-IDF vectorizer (auto-generated)
├── templates/
│   └── index.html       ← Main frontend page
└── static/
    ├── css/style.css    ← Styles
    └── js/app.js        ← Frontend JavaScript
```

---

## 🛠️ Prerequisites — Install These First

### 1. Python 3.8 or higher
Download from: https://www.python.org/downloads/
✅ During installation, check **"Add Python to PATH"**

Verify: `python --version`

### 2. pip (comes with Python)
Verify: `pip --version`

---

## 🚀 Setup & Run (Step by Step)

### Step 1 — Open Terminal / Command Prompt
- **Windows**: Press `Win + R`, type `cmd`, press Enter
- **Mac/Linux**: Open Terminal

### Step 2 — Navigate to Project Folder
```bash
cd path/to/spam-detector
# Example: cd C:\Users\YourName\Desktop\spam-detector
```

### Step 3 — (Recommended) Create Virtual Environment
```bash
# Create
python -m venv venv

# Activate — Windows:
venv\Scripts\activate

# Activate — Mac/Linux:
source venv/bin/activate
```

### Step 4 — Install Dependencies
```bash
pip install -r requirements.txt
```

This installs:
| Package        | Version  | Purpose                              |
|---------------|----------|--------------------------------------|
| flask         | 3.0.3    | Web server & REST API                |
| flask-cors    | 4.0.1    | Cross-origin request handling        |
| scikit-learn  | 1.5.1    | Machine learning (Naive Bayes, TF-IDF)|
| numpy         | 1.26.4   | Numerical operations                 |

### Step 5 — Run the Server
```bash
python app.py
```

You will see:
```
🔧 Training model for the first time...
✅ Model ready!
🚀 Starting Spam Email Detector...
📡 Open http://127.0.0.1:5000 in your browser
```

> **Note**: The first run automatically trains and saves the ML model. Subsequent runs load it instantly.

### Step 6 — Open in Browser
Go to: **http://127.0.0.1:5000**

---

## 🎯 Features

- **Real-time spam detection** using Naive Bayes classifier
- **TF-IDF vectorisation** with 10,000 features and bigrams
- **Probability scores** for both SPAM and HAM
- **Feature analysis**: keyword count, caps ratio, URL detection, etc.
- **Human-readable explanations** of why an email was flagged
- **Sample emails** for quick testing
- **REST API** at `/predict` (POST) and `/stats` (GET)

---

## 🤖 How the Model Works

1. **Dataset**: SMS Spam Collection (5,572 samples, 13.4% spam)
2. **Preprocessing**: Lowercase, URL normalisation, number replacement, punctuation removal
3. **Vectorisation**: TF-IDF with unigrams + bigrams (10,000 features)
4. **Model**: MultinomialNB with alpha=0.1 (Laplace smoothing)
5. **Accuracy**: ~97.8% on held-out test set

---

## 🔌 API Reference

### POST /predict
```json
Request:  { "email": "Your email text here" }
Response: {
  "prediction": "spam" | "ham",
  "spam_probability": 98.5,
  "ham_probability": 1.5,
  "confidence": 98.5,
  "features": { "length": 320, "spam_keyword_count": 5, ... },
  "reasons": ["Contains 5 spam keyword(s)", "Has URLs", ...]
}
```

### GET /stats
Returns model metadata (accuracy, dataset size, algorithm).

---

## 🧪 Testing the API Manually (optional)

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"email": "Congratulations! You won a FREE prize! Click now!"}'
```

---

## 📚 Technologies Used

| Layer      | Technology              |
|-----------|-------------------------|
| Backend   | Python 3, Flask         |
| ML        | scikit-learn (Naive Bayes, TF-IDF) |
| Frontend  | HTML5, CSS3, Vanilla JS |
| API       | RESTful JSON API        |
| Dataset   | SMS Spam Collection     |

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `Address already in use` | Change port in app.py: `app.run(port=5001)` |
| Page not loading | Make sure `python app.py` is still running |
| Model not training | Check internet (for dataset download) or it uses embedded data |

---

*Built as a college submission project demonstrating NLP-based email classification.*
