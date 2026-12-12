# PROJECT_CONTEXT.md

Read this file fully before creating or changing anything in this repo.

## 1. Project

- Course: CS-344L Artificial Intelligence Lab, Air University Islamabad, Fall 2026, instructor Maryam Wardah
- Project: Group 12, SMS Spam Detection System. Classify an SMS as `spam` or `ham`.
- Team (4): Shadan (lead, SH), Ayan (AY), Ali Imran (AL), Azeem (AZ)
- Our deadline: 19 Dec 2026. Official due date: 21 Dec 2026.
- Language: Python only. Report: LaTeX, IEEE conference template.

### What the teacher requires
1. Clean SMS text, make Bag-of-Words / TF-IDF features
2. Multinomial Naive Bayes written **from scratch** with Laplace smoothing
3. Compare with Scikit-learn Naive Bayes and Logistic Regression
4. UCI SMS Spam Collection + at least 50 local messages (anonymised)
5. Handle class imbalance
6. Report precision, recall and F1, not only accuracy
7. Show the most spammy words
8. Simple interface to test a new message
9. Ethics section (privacy, false positives, bias, misuse)
10. Bonus (optional): Roman-Urdu scam messages, DistilBERT comparison

### Our extra features
- "Why?" panel: shows which words pushed a message toward spam or ham
- Tricky-messages test: real bank alerts, OTPs and delivery messages that look like spam

## 2. Rules for the agent and for the team

1. Scaffold only. Do not implement logic. Every function and class from section 5 is a stub that raises `NotImplementedError`.
2. No comments and no docstrings in any code file.
3. Do not add files, folders, packages or dependencies that are not listed here.
4. Do not rename or move anything listed here. The structure is final.
5. Never put private data in Git. `data/private/` is ignored. Only anonymised files go in `data/local/`.
6. Never put tokens, passwords or real phone numbers anywhere in the repo.
7. One owner per file. Only the owner edits it. Ask the owner or send a pull request for other changes.
8. Shared files (`config.py`, `requirements.txt`, `pyproject.toml`, `README.md`, this file) change only through a pull request that Shadan approves.
9. Random seed is always `RANDOM_SEED` from `spamdetect/config.py`.
10. Fit cleaners, vectorizers and models on training data only. Never fit on validation or test data.

## 3. Final structure

Owner codes: SH Shadan, AY Ayan, AL Ali, AZ Azeem.

```
sms-spam-detection/
├── README.md                              SH
├── PROJECT_CONTEXT.md                     SH
├── .gitignore                             SH
├── pyproject.toml                         SH
├── requirements.txt                       SH
├── requirements-bonus.txt                 AY
├── conftest.py                            SH
│
├── data/
│   ├── README.md                          AL
│   ├── raw/uci/.gitkeep                   AY
│   ├── private/.gitkeep                   AL
│   ├── local/
│   │   ├── local_messages.csv             AY
│   │   └── tricky_messages.csv            AZ
│   ├── processed/.gitkeep                 AY
│   └── splits/split_ids.json              AZ
│
├── spamdetect/
│   ├── __init__.py                        SH
│   ├── config.py                          SH
│   ├── data/
│   │   ├── __init__.py                    SH
│   │   ├── load_uci.py                    AY
│   │   ├── merge_local.py                 AY
│   │   ├── privacy.py                     AL
│   │   └── splits.py                      AZ
│   ├── text/
│   │   ├── __init__.py                    SH
│   │   ├── simple_cleaner.py              AL
│   │   ├── sms_cleaner.py                 AL
│   │   └── vectorize.py                   AY
│   ├── models/
│   │   ├── __init__.py                    SH
│   │   ├── naive_bayes.py                 SH
│   │   ├── baselines.py                   AY
│   │   ├── imbalance.py                   AZ
│   │   └── model_io.py                    AY
│   ├── evaluation/
│   │   ├── __init__.py                    SH
│   │   ├── metrics.py                     AL
│   │   └── results_io.py                  SH
│   ├── explain/
│   │   ├── __init__.py                    SH
│   │   └── token_evidence.py              SH
│   └── bonus/
│       ├── __init__.py                    SH
│       ├── roman_urdu.py                  AL
│       └── distilbert_model.py            AY
│
├── experiments/
│   ├── e1_e2_uci_vs_local.py              SH
│   ├── e3_compare_models.py               AY
│   ├── e4_imbalance.py                    AZ
│   ├── e5_bow_vs_tfidf.py                 AL
│   ├── e6_spammy_words.py                 AL
│   ├── e7_tricky_messages.py              AZ
│   ├── freeze_final_model.py              SH
│   └── bonus_distilbert.py                AY
│
├── app/
│   ├── streamlit_app.py                   AY
│   ├── why_panel.py                       SH
│   ├── compare_tab.py                     AL
│   └── info_panels.py                     AZ
│
├── tests/
│   ├── test_privacy.py                    AL
│   ├── test_cleaners.py                   AL
│   ├── test_metrics.py                    AL
│   ├── test_splits.py                     AZ
│   ├── test_naive_bayes.py                AZ
│   └── test_model_io.py                   AY
│
├── results/
│   ├── tables/.gitkeep                    SH
│   └── figures/.gitkeep                   SH
│
├── artifacts/final/.gitkeep               AY
│
├── notebooks/colab_runner.ipynb           SH
│
├── report/
│   ├── main.tex                           SH
│   ├── references.bib                     SH
│   └── sections/
│       ├── abstract.tex                   AL
│       ├── introduction.tex               AL
│       ├── related_work.tex               AL
│       ├── dataset.tex                    AY
│       ├── methodology.tex                AY
│       ├── results.tex                    AZ
│       ├── ethics.tex                     SH
│       ├── conclusion.tex                 SH
│       └── contributions.tex              SH
│
├── slides/.gitkeep                        AY
│
└── docs/
    ├── anonymisation_checklist.md         AL
    ├── data_sources.md                    AY
    └── ai_use_declaration.md              SH
```

### Why this layout
- Each member owns separate files, so two people never edit the same file.
- The report has one file per section for the same reason.
- `spamdetect/` is an installed package (`pip install -e .`), so imports work the same in VS Code, Colab, tests and Streamlit.
- Experiments are plain scripts. They only call code from `spamdetect/` and write to `results/`.

## 4. Data rules

| Folder | Contents | In Git? |
|---|---|---|
| `data/raw/uci/` | Downloaded UCI SMS Spam Collection | No (downloaded by `load_uci.py`) |
| `data/private/` | Raw collected messages before anonymising | Never |
| `data/local/` | Anonymised local messages and tricky messages | Yes |
| `data/processed/` | Generated cleaned data | No |
| `data/splits/` | Saved split IDs | Yes |

CSV columns for every dataset: `id,text,label,source,language`
- `label`: `spam` or `ham`
- `source`: `uci`, `local` or `tricky`
- `language`: `en`, `roman_ur` or `mixed`

Splits:
- UCI: remove duplicates first, then 70 / 15 / 15 stratified train / validation / test
- Local: keep 20 messages as a local test set that is never used in training
- Tricky messages are never used in training or tuning

## 5. Interfaces (stubs the agent creates)

Labels inside models: `1` = spam, `0` = ham.

```
spamdetect/config.py
    RANDOM_SEED = 42
    PROJECT_ROOT, DATA_DIR, RESULTS_DIR, ARTIFACTS_DIR (pathlib paths)
    SPLIT_RATIOS = (0.70, 0.15, 0.15)
    LOCAL_TEST_SIZE = 20

spamdetect/data/load_uci.py
    download_uci() -> Path
    load_uci() -> DataFrame

spamdetect/data/merge_local.py
    load_local() -> DataFrame
    load_tricky() -> DataFrame

spamdetect/data/privacy.py
    anonymise(text: str) -> str
    anonymise_file(in_path, out_path) -> None

spamdetect/data/splits.py
    make_splits(uci_df, local_df) -> dict
    save_splits(splits: dict) -> None
    load_splits() -> dict

spamdetect/text/simple_cleaner.py
    clean_simple(text: str) -> list[str]

spamdetect/text/sms_cleaner.py
    clean_sms(text: str) -> list[str]

spamdetect/text/vectorize.py
    build_vectorizer(kind: str, cleaner: str)
        kind in {"bow", "tfidf"}, cleaner in {"simple", "sms"}
        returns object with fit(texts), transform(texts), fit_transform(texts),
        vocabulary_ (dict token -> column index); transform returns scipy CSR

spamdetect/models/naive_bayes.py
    class MultinomialNaiveBayes(alpha: float = 1.0)
        fit(X, y) -> self
        predict(X) -> ndarray
        predict_proba(X) -> ndarray shape (n, 2)
        attributes: class_log_prior_, feature_log_prob_ (2 x vocab size)

spamdetect/models/baselines.py
    build_sklearn_nb(alpha: float = 1.0)
    build_logreg(class_weight=None)

spamdetect/models/imbalance.py
    oversample(X, y, seed: int) -> tuple
    compute_class_weights(y) -> dict

spamdetect/models/model_io.py
    save_bundle(path, cleaner: str, vectorizer, model) -> None
    load_bundle(path) -> dict

spamdetect/evaluation/metrics.py
    compute_metrics(y_true, y_pred) -> dict
        keys: accuracy, precision, recall, f1, fpr, confusion_matrix

spamdetect/evaluation/results_io.py
    save_table(df, name: str) -> Path
    save_figure(fig, name: str) -> Path

spamdetect/explain/token_evidence.py
    explain_message(bundle: dict, text: str, top_k: int = 10) -> dict
        keys: label, spam_probability, spam_words, ham_words

spamdetect/bonus/roman_urdu.py
    normalise_roman_urdu(text: str) -> str

spamdetect/bonus/distilbert_model.py
    train_distilbert(train_df, val_df) -> object
    predict_distilbert(model, texts) -> ndarray
```

Each file in `experiments/` has one `main()` function and an `if __name__ == "__main__"` block that calls it.
Each file in `app/` (except `streamlit_app.py`) exposes one `render()` function that `streamlit_app.py` calls.

## 6. Experiments

| File | Question |
|---|---|
| e1_e2_uci_vs_local.py | Train on UCI only vs UCI + local training messages, both tested on the 20 local test messages |
| e3_compare_models.py | Our Naive Bayes vs sklearn Naive Bayes vs Logistic Regression |
| e4_imbalance.py | No fix vs class weights vs oversampling |
| e5_bow_vs_tfidf.py | Bag-of-Words vs TF-IDF |
| e6_spammy_words.py | Top spam-indicating words |
| e7_tricky_messages.py | False positives on bank alerts, OTPs and deliveries |
| freeze_final_model.py | Choose the final model using validation results only, save to `artifacts/final/` |
| bonus_distilbert.py | Optional: DistilBERT comparison (Colab/Kaggle GPU) |

All tables go to `results/tables/`, all plots to `results/figures/`.

## 7. Git workflow

- Never push to `main` directly.
- One branch per task: `ayan/vectorizer`, `ali/privacy`, `azeem/splits`, `shadan/naive-bayes`
- Start every task with `git pull origin main`
- Small commits, clear messages, each member commits from their own GitHub account
- Open a pull request to `main`. Shadan reviews and merges.
- Jira project key: SCRUM. Put the task key in the branch or commit message when possible.

## 8. Commands (run from the repo root)

```
pip install -e .
pip install -r requirements.txt
python -m pytest
python experiments/e3_compare_models.py
streamlit run app/streamlit_app.py
```

Python 3.10 or newer.

## 9. Google Colab

Colab is only for work that needs a GPU (DistilBERT bonus) or for a teammate without a good laptop. Everything else runs on a normal CPU in seconds.

```
from getpass import getpass
token = getpass("GitHub token: ")
!git clone https://{token}@github.com/OWNER/REPO.git
%cd REPO
!pip install -e .
```

- Never upload `data/private/` to Colab or Google Drive.
- Do not commit notebook outputs.
- Colab files are deleted when the session ends. Commit and push before closing.
