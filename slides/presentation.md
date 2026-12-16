# SMS Spam Detection for Pakistani Messages

**Group 12 — CS-344L Artificial Intelligence Lab, Air University Islamabad (Fall 2026)**  
Team: Shadan, Ayan, Ali Imran, Azeem

---

## 1. Problem Statement

- Pakistani SMS scams include fake JazzCash/Easypaisa prizes, BISP/Ehsaas claims, loan-app offers, and phishing.
- Legitimate OTP, bank, courier, and bill messages can look suspicious.
- Goal: an explainable spam detector for decision support, never automatic blocking.

---

## 2. Dataset and Privacy

- UCI SMS Spam Collection: 5,574 raw records → 5,159 deduplicated messages (4,517 ham; 642 spam).
- UCI split: 3,611 train / 774 validation / 774 test.
- Local V2 data: 87 reviewed messages.
  - Run A synthetic training: 40 spam, 20 ham.
  - Holdout: 15 real public-web spam and 12 synthetic-test ham.
  - Tricky set: 25 synthetic legitimate-looking ham messages.
- Private inputs remain outside Git; phone, URL, email, ID, and name placeholders are used.

---

## 3. Method

- Cleaners: simple lowercase words versus SMS-aware placeholders, numbers, OTP words, and currency tokens.
- Features: Bag-of-Words and TF-IDF, fitted only on training data.
- Models: scratch Multinomial Naive Bayes, scikit-learn Naive Bayes, and Logistic Regression.
- Selection: UCI validation spam F1; no tuning on UCI test, local holdout, or tricky messages.

---

## 4. Frozen Model

- Selected from validation: SMS-aware cleaner + Bag-of-Words + scratch Naive Bayes ($\alpha=0.5$).
- Validation: F1 0.9579, precision 0.9785, recall 0.9381, FP 2, FN 6.
- Frozen UCI test: F1 0.9534, precision 0.9485, recall 0.9583, FP 5, FN 4.
- `bundle.joblib` saves the exact cleaner, vectorizer, model, and configuration used by the demo.

---

## 5. Local and Safety Results

- UCI-only local holdout: F1 0.6667, FP 5, FN 5.
- UCI + synthetic Run A: F1 0.7895, recall 1.0000, but FP rises to 8.
- E7 tricky set: 22 of 25 legitimate-looking synthetic messages predicted as spam (88% false-positive rate).
- Lesson: benchmark performance does not make automated blocking safe.

---

## 6. Interactive Demo

- Streamlit tabs: Detector, Compare models, Safety, and About.
- Detector displays SPAM/HAM, a model spam score, and a "Why?" token-evidence panel.
- Compare tab loads the saved tables and figures.
- The app never stores input or blocks/deletes messages.

---

## 7. Ethics and Takeaways

- Protect privacy: anonymise inputs and keep raw data out of Git.
- Explain limitations: small real-local sample; synthetic and real results remain separate.
- A false positive on an OTP, bank alert, or courier message can be costly.
- 39 automated tests pass; all reported values come from saved experiment outputs.
