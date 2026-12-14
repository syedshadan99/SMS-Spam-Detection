# SMS Spam Detection System

Group 12 SMS Spam Detection System for CS-344L Artificial Intelligence Lab (Air University Islamabad, Fall 2026). This project classifies SMS messages as `spam` or `ham` using Bag-of-Words and TF-IDF representations, a from-scratch Multinomial Naive Bayes classifier with Laplace smoothing, and Scikit-learn baselines, while addressing class imbalance, local/tricky Pakistani messages, and token-level explainability.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run Tests

```bash
python -m pytest -v
```

## Run Experiments (In Order)

1. Validation experiments (before freezing the final model):
```bash
python experiments/e3_compare_models.py
python experiments/e5_bow_vs_tfidf.py
python experiments/e4_imbalance.py
```

2. Freeze the final model on validation data:
```bash
python experiments/freeze_final_model.py
```

3. Post-freeze evaluations:
```bash
python experiments/e1_e2_uci_vs_local.py
python experiments/e6_spammy_words.py
python experiments/e7_tricky_messages.py
```

## Run the Demo App

```bash
streamlit run app/streamlit_app.py
```
