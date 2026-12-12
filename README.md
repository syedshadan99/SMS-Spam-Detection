# SMS Spam Detection System

Group 12 SMS Spam Detection System for CS-344L Artificial Intelligence Lab (Air University Islamabad, Fall 2026). This project classifies SMS messages as `spam` or `ham` using Bag-of-Words and TF-IDF representations, a from-scratch Multinomial Naive Bayes classifier with Laplace smoothing, and Scikit-learn baselines, while addressing class imbalance, local/tricky messages, and token-level explainability.

## Installation

```bash
pip install -e .
pip install -r requirements.txt
```

## Run

```bash
python -m pytest
python experiments/e3_compare_models.py
streamlit run app/streamlit_app.py
```
