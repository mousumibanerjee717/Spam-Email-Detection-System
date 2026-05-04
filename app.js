/* ── SpamGuard Frontend App ── */

const emailInput  = document.getElementById("emailInput");
const charCount   = document.getElementById("charCount");
const analyzeBtn  = document.getElementById("analyzeBtn");
const clearBtn    = document.getElementById("clearBtn");
const sampleSpam  = document.getElementById("sampleSpam");
const sampleHam   = document.getElementById("sampleHam");
const resultSection = document.getElementById("resultSection");

// Sample texts
const SPAM_SAMPLE = `CONGRATULATIONS!!! You have been SELECTED as our lucky winner!

You have WON a $1,000,000 cash prize in our International Lottery! This is not a joke!

To CLAIM your prize immediately, click the link below:
http://claim-your-prize-now.xyz/winner

You must respond within 24 HOURS or your prize will be FORFEITED!!!

Send your full name, address, and bank account details to: lottery.winner@fake.com

Call us NOW at 1-800-555-FAKE to confirm!

This is a GUARANTEED, RISK-FREE offer! ACT NOW!!! 💰💰💰`;

const HAM_SAMPLE = `Hi Sarah,

I hope this email finds you well. I wanted to follow up on our meeting last Thursday regarding the Q3 project timeline.

After reviewing the notes, I think we should move the deadline to the 25th to give the team enough buffer for testing. Could you please confirm if this works for everyone on your end?

Also, please find attached the updated budget spreadsheet that I promised to send.

Looking forward to hearing from you.

Best regards,
Michael`;

/* ── Char counter ── */
emailInput.addEventListener("input", () => {
  charCount.textContent = emailInput.value.length;
});

/* ── Clear ── */
clearBtn.addEventListener("click", () => {
  emailInput.value = "";
  charCount.textContent = "0";
  resultSection.hidden = true;
  emailInput.focus();
});

/* ── Sample buttons ── */
sampleSpam.addEventListener("click", () => {
  emailInput.value = SPAM_SAMPLE;
  charCount.textContent = SPAM_SAMPLE.length;
  resultSection.hidden = true;
  emailInput.scrollIntoView({ behavior: "smooth", block: "center" });
});

sampleHam.addEventListener("click", () => {
  emailInput.value = HAM_SAMPLE;
  charCount.textContent = HAM_SAMPLE.length;
  resultSection.hidden = true;
  emailInput.scrollIntoView({ behavior: "smooth", block: "center" });
});

/* ── Analyse ── */
analyzeBtn.addEventListener("click", analyzeEmail);
emailInput.addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "Enter") analyzeEmail();
});

async function analyzeEmail() {
  const text = emailInput.value.trim();
  if (!text) {
    shakeInput();
    return;
  }

  // Show loading state
  setLoading(true);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: text })
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || "Server error");
    }

    const data = await res.json();
    displayResult(data);

  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

function displayResult(data) {
  const isSpam = data.prediction === "spam";

  // Verdict banner
  const banner = document.getElementById("verdictBanner");
  banner.className = `verdict-banner ${isSpam ? "is-spam" : "is-ham"}`;
  document.getElementById("verdictIcon").textContent = isSpam ? "🚫" : "✅";
  document.getElementById("verdictLabel").textContent = isSpam
    ? "SPAM DETECTED" : "LEGITIMATE EMAIL (HAM)";
  document.getElementById("verdictConf").textContent =
    `Confidence: ${data.confidence.toFixed(1)}% — Model: Naive Bayes + TF-IDF`;

  // Probability bars (animate after reveal)
  const spamProbEl = document.getElementById("spamProb");
  const hamProbEl  = document.getElementById("hamProb");
  const spamBar    = document.getElementById("spamBar");
  const hamBar     = document.getElementById("hamBar");

  spamProbEl.textContent = data.spam_probability.toFixed(1) + "%";
  hamProbEl.textContent  = data.ham_probability.toFixed(1) + "%";

  // Show section first, then animate bars
  resultSection.hidden = false;
  requestAnimationFrame(() => {
    setTimeout(() => {
      spamBar.style.width = data.spam_probability + "%";
      hamBar.style.width  = data.ham_probability + "%";
    }, 100);
  });

  // Feature chips
  const featureGrid = document.getElementById("featureGrid");
  featureGrid.innerHTML = "";
  const f = data.features;

  const features = [
    { label: "Length",       value: f.length,           highlight: f.length > 300 },
    { label: "Words",        value: f.word_count,        highlight: false },
    { label: "Caps Ratio",   value: (f.uppercase_ratio * 100).toFixed(0) + "%", highlight: f.uppercase_ratio > 0.3 },
    { label: "! Count",      value: f.exclamation_count, highlight: f.exclamation_count > 2 },
    { label: "Has URL",      value: f.has_url ? "Yes" : "No", highlight: f.has_url === 1 },
    { label: "Has Phone",    value: f.has_phone ? "Yes" : "No", highlight: f.has_phone === 1 },
    { label: "$ Count",      value: f.dollar_count,      highlight: f.dollar_count > 0 },
    { label: "Spam Keywords",value: f.spam_keyword_count,highlight: f.spam_keyword_count > 0 },
  ];

  features.forEach(feat => {
    const chip = document.createElement("div");
    chip.className = `feature-chip${feat.highlight ? " highlight" : ""}`;
    chip.innerHTML = `<div class="fc-label">${feat.label}</div><div class="fc-value">${feat.value}</div>`;
    featureGrid.appendChild(chip);
  });

  // Reasons
  const reasonsList = document.getElementById("reasonsList");
  reasonsList.innerHTML = "";
  data.reasons.forEach(r => {
    const li = document.createElement("li");
    li.textContent = "→ " + r;
    reasonsList.appendChild(li);
  });

  // Scroll to result
  setTimeout(() => {
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }, 150);
}

function setLoading(state) {
  const btnText   = analyzeBtn.querySelector(".btn-text");
  const btnLoader = analyzeBtn.querySelector(".btn-loader");
  analyzeBtn.disabled = state;
  btnText.hidden   = state;
  btnLoader.hidden = !state;
}

function shakeInput() {
  emailInput.style.borderColor = "var(--spam-col)";
  emailInput.style.animation = "none";
  emailInput.offsetHeight; // reflow
  emailInput.style.animation = "shake 0.4s ease";
  setTimeout(() => {
    emailInput.style.borderColor = "";
    emailInput.style.animation = "";
  }, 500);

  // inject shake keyframe if not present
  if (!document.getElementById("shakeKF")) {
    const style = document.createElement("style");
    style.id = "shakeKF";
    style.textContent = `@keyframes shake {
      0%,100%{transform:translateX(0)}
      20%{transform:translateX(-8px)}
      40%{transform:translateX(8px)}
      60%{transform:translateX(-6px)}
      80%{transform:translateX(6px)}
    }`;
    document.head.appendChild(style);
  }
}

function showError(msg) {
  const banner = document.getElementById("verdictBanner");
  banner.className = "verdict-banner is-spam";
  document.getElementById("verdictIcon").textContent = "⚠️";
  document.getElementById("verdictLabel").textContent = "Error: " + msg;
  document.getElementById("verdictConf").textContent = "Check that the Flask server is running on port 5000.";
  document.getElementById("featureGrid").innerHTML = "";
  document.getElementById("reasonsList").innerHTML = "";
  resultSection.hidden = false;
}

// Load model stats on page load
fetch("/stats")
  .then(r => r.json())
  .then(data => {
    document.getElementById("modelBadge").innerHTML = `
      <span class="dot pulse"></span>
      Model: ${data.model.split(" ")[0]} · Acc: ${data.accuracy}
    `;
  })
  .catch(() => {}); // silently ignore
