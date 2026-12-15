# MASTER_ARCHITECTURE.md

Group 12, SMS Spam Detection System. CS-344L Artificial Intelligence Lab, Air University Islamabad, Fall 2026.

This is the single source of truth for the repo, the team and the coding agent. It replaces PROJECT_CONTEXT.md (delete that file after adding this one). If this file and the code disagree, this file wins for design and the agent must report the difference.

Contents: 0 How to use, 1 Agent protocol, 2 Project, 3 Teacher requirements, 4 Rules, 5 Repo structure and root files, 6 Data, 7 Text and features, 8 Models, 9 Interfaces, 10 Experiments, 11 Demo app, 12 Tasks in order, 13 Report, 14 Tests, 15 Git and commands, 16 Bonus and Colab, 17 Risks, 18 Viva, 19 Final checklist, Appendix A search prompt, Appendix B changes to existing code, Appendix C glossary.

## 0. How to use this file

Each member opens the repo in their IDE, starts the coding agent and gives this prompt:

```
Read MASTER_ARCHITECTURE.md fully. I am <NAME>. Run the status check from section 1, then find my next unfinished task in section 12 and work on it by the agent protocol.
```

## 1. Agent protocol

1. Read this whole file before doing anything.
2. If the member did not say who they are (Shadan, Ayan, Ali, Azeem), ask.
3. Status check first. Compare the repo with section 5. For every file report one of: missing, stub (only `NotImplementedError`), or implemented. Run `python -m pytest` and report the result. Development already started from an older file, so never assume a file is empty. Show the report to the member.
4. Take the member's tasks in order from section 12. A task with code files is done when its files are implemented and its tests pass. A task without code files (collecting, verifying, reviewing, zip, viva) cannot be checked by you: ask the member whether it is done and give a short checklist if they want one.
5. Check the "Needs" column (Jira keys). If something needed is not done, say so and offer the next task that does not depend on it.
6. Before changing any file, tell the member in a few lines: task key, files you will change, what you will write, and which tests you will run. Wait for "go".
7. Change only the files named for that task. No extra files, folders, packages or dependencies. Never edit another member's file. If an interface must change, tell the member to talk to the file's owner.
8. Existing code: never delete or rename working code. If you must extend a function that already exists, add optional parameters with defaults (see Appendix B).
9. Code has no comments and no docstrings. Use plain, simple Python that a student can explain in a viva. Always open files with `encoding="utf-8"`.
10. Never invent data. Never write, search for, translate or "improve" SMS messages yourself, not for training, testing or the demo's real data. If real messages are needed, give the member the prompt from Appendix A, wait for their CSV files, and only check the format. Made-up messages are allowed only in `tests/` and in `info_panels.SAMPLES`, and must contain no real names, numbers or links.
11. Never open, read, print, summarise or quote anything in `data/private/`. It holds collected messages that must not be sent to an AI tool.
12. Never invent numbers. Every number in results, report or app must come from a real run.
13. Run the task's tests and show the result.
14. After the work, explain in 5 to 8 plain lines what the code does and what the member must be ready to explain in the viva.
15. Give the branch name, commit message and pull request text. The pull request text must include "AI help used: yes/no, what for". Shadan collects these for the AI-use declaration.
16. Do not run `git push`. The member pushes.

## 2. Project in simple words

A program that reads an SMS and says `spam` (scam, junk) or `ham` (normal). It learns from labelled messages. Our own Naive Bayes counts how often each word appears in spam and in ham, then scores a new message. We compare it with Scikit-learn models, test it on real Pakistani messages, explain its decisions, and show a demo.

We want a real training experience, not only a finished project. So we train on the public UCI data (plus our local training messages), then test on unseen real Pakistani messages found on the web, and report honestly whatever happens, even if the result is weak.

Success means: a correct from-scratch Naive Bayes, fair experiments without data leakage, honest results, a demo that explains itself, and every member able to defend the whole project in the viva.

Team: Shadan (lead, SH), Ayan (AY), Ali Imran (AL), Azeem (AZ).
Own target: finish by 19 Dec 2026. Official due date: 21 Dec 2026.
Tracking: Jira project SCRUM, three sprints (1: 8-12 Dec, 2: 13-17 Dec, 3: 18-19 Dec). Dates may move, order and "Needs" do not.
Python 3.10 or newer (team has 3.13). Everyone works on Windows in an IDE. No GPU on laptops. Colab or Kaggle only for the optional DistilBERT bonus.

Non-goals: reading real phone SMS, phone permissions, auto-blocking, user accounts, microservices.

## 3. What the teacher requires

Required:
1. Clean SMS text and make Bag-of-Words / TF-IDF features
2. Multinomial Naive Bayes from scratch with Laplace smoothing
3. Compare with Scikit-learn Naive Bayes and Logistic Regression
4. UCI SMS Spam Collection plus at least 50 local messages, anonymised
5. Handle class imbalance
6. Report precision, recall and F1, not only accuracy
7. Show the most spammy words
8. Simple interface to test a new message
9. Ethics section covering global and Pakistani context (privacy, bias, safety, misuse)
10. Compare at least two approaches, with tables and plots

Bonus (optional): Roman-Urdu scam messages, DistilBERT comparison.

Deliverables:
- GitHub repo (commits from every member) plus a zipped copy of the final code
- README with install and run steps
- Working demo
- Report of 8 to 15 pages, IEEE conference template, written in LaTeX. Sections in this order: Abstract, Introduction and Problem Statement, Related Work, Dataset, Methodology, Implementation, Experiments and Results, Ethical Considerations, Conclusion and Future Work, References, Member Contributions

Rules:
- Copied code or projects means an F. Cite every dataset, library and source.
- AI tool use must be declared in the report. Every member must still explain all the code.
- Marks: Implementation 30, Demo/presentation/viva 20 (individual), Progress review 15, Evaluation 15, Proposal 10, Report 10.
- Each member is marked individually in the viva on the whole project. Commit history is checked.

Open items, not in the teacher's document: dates for the Proposal and Progress Review are unknown. Ask the instructor (Maryam Wardah) and check the Excel sheet that the document mentions. Whether the Proposal was already submitted is also unknown. The content for both is in section 12 (SCRUM-new-1 and SCRUM-new-2, to be created in Jira).

Ask the instructor whether synthetic local messages count toward the 50 local messages. If not, we need 50 real ones.

Our extra features:
- "Why?" panel: shows which words pushed the message toward spam or ham
- Tricky-messages test: real bank alerts, OTPs and deliveries that look like spam

## 4. Rules for everyone

1. Never put private data in Git. `data/private/` is ignored. Only anonymised, reviewed files go in `data/local/`.
2. No tokens, passwords, real phone numbers, personal names or raw links anywhere in the repo, screenshots or report.
3. One owner per file. Only the owner edits it.
4. Shared files (`config.py`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `README.md`, this file) change only through a pull request that Shadan approves.
5. Random seed is always `RANDOM_SEED` from `spamdetect/config.py`.
6. Fit cleaners, vectorizers and models on training data only. Use validation data to choose settings. Never fit or tune on test, local holdout or tricky data.
7. Do not look at individual local holdout errors until the final model is frozen.
8. Predictions are decision support. The app never deletes or blocks anything.
9. Only load model files made by our own team. Never load a downloaded joblib file.
10. Use `pathlib.Path` for paths. Read and write files with `encoding="utf-8"` (Windows defaults break Roman-Urdu text). Code must work with pandas 2.2 and with pandas 3.
11. If results are bad, report them honestly. Never tune on the local holdout to make them look better.
12. The report must say: the local training data is synthetic (GPT-written from public patterns); the real web messages are test only, and each was checked at its source page; run B and run C are synthetic test data. Results on real messages and on synthetic messages are reported separately.

## 5. Repository structure and root files

Owner codes: SH Shadan, AY Ayan, AL Ali, AZ Azeem. [NEW] marks files added since the first scaffold. The structure is final. Do not rename or move anything.

```
sms-spam-detection/
├── README.md                              SH (final text by AY via PR)
├── MASTER_ARCHITECTURE.md                 SH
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
│   │   └── tricky_messages.csv            AY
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
│       ├── implementation.tex             AY   [NEW]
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
    ├── ai_use_declaration.md              SH
    ├── proposal.md                        SH   [NEW]
    └── progress_review.md                 SH   [NEW]
```

Notes:
- `tricky_messages.csv` is now owned by AY because `merge_local.py` writes both CSV files.
- Exceptions to the owner rule, both by pull request approved by Shadan: AY writes the final `README.md` (SCRUM-50). SH writes `config.py` constants and `results_io.py` early inside SCRUM-10 because everyone needs them.

### 5.1 pyproject.toml (exact content, tested)

A bare pyproject fails with "Multiple top-level packages discovered" because the repo has several top-level folders. The `packages.find` part is required.

```
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "spamdetect"
version = "0.1.0"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
include = ["spamdetect*"]
```

### 5.2 requirements.txt (exact content, tested to resolve)

```
numpy>=2.1
pandas>=2.2.3
scipy>=1.14
scikit-learn>=1.5.2
matplotlib>=3.9
joblib>=1.4
streamlit>=1.40
pytest>=8.3
```

`requirements-bonus.txt`: `torch`, `transformers`, `datasets`. After the final tested run, Shadan writes the exact versions into the README.

### 5.3 .gitignore (exact content)

```
.venv/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
.ipynb_checkpoints/
.env
.streamlit/secrets.toml
.idea/
.vscode/
data/private/*
!data/private/.gitkeep
data/raw/uci/*
!data/raw/uci/.gitkeep
data/processed/*
!data/processed/.gitkeep
*.aux
*.log
*.out
*.bbl
*.blg
*.synctex.gz
*.fls
*.fdb_latexmk
```

Do not ignore `*.joblib`, `results/` or `artifacts/final/`. The saved model and the result tables must be committed so the app and report work after a fresh clone.

### 5.4 conftest.py

An empty file in the repo root.

### 5.5 spamdetect/config.py (exact constants)

```
RANDOM_SEED = 42
PROJECT_ROOT, DATA_DIR, RESULTS_DIR, TABLES_DIR, FIGURES_DIR, ARTIFACTS_DIR   (pathlib paths)
FINAL_BUNDLE_PATH = ARTIFACTS_DIR / "final" / "bundle.joblib"
FINAL_CONFIG_PATH = ARTIFACTS_DIR / "final" / "final_config.json"
SPLIT_RATIOS = (0.70, 0.15, 0.15)
LOCAL_TEST_SIZE = 20
MIN_HOLDOUT_PER_CLASS = 6
LABEL_TO_INT = {"ham": 0, "spam": 1}
INT_TO_LABEL = {0: "ham", 1: "spam"}
CLEANERS = ("simple", "sms")
FEATURES = ("bow", "tfidf")
MODEL_TYPES = ("scratch_nb", "sklearn_nb", "logreg")
IMBALANCE_METHODS = ("none", "class_weight", "oversample")
DEFAULT_CLEANER = "sms"
DEFAULT_FEATURES = "bow"
THRESHOLD = 0.5
MAX_INPUT_CHARS = 2000
MIN_TOKEN_COUNT = 5
TOP_WORDS = 20
ALPHA_GRID = (0.1, 0.5, 1.0)
LOGREG_C_GRID = (0.1, 1.0, 10.0)
```

## 6. Data

### 6.1 Sources

| Data | Source | Size | Role |
|---|---|---|---|
| UCI SMS Spam Collection | UCI Machine Learning Repository, dataset 228, Almeida and Hidalgo (2011), DOI 10.24432/C5CC84, licence CC BY 4.0. Introductory paper: Almeida, Gomez Hidalgo, Yamakami, ACM DocEng 2011 | 5,574 English messages | Main training and internal comparison |
| Real web messages | Exact SMS text quoted on public Pakistani pages, found with AI search, each checked at its page | about 16 spam | Test only (source local) |
| Synthetic run A | GPT-written from public scam and alert patterns | 40 spam, 20 ham | Training only (source synthetic) |
| Synthetic run B | Same method, separate run | 12 ham | Test only (source synthetic_test) |
| Synthetic run C | Same method, separate run | 25 ham that look suspicious | E7 only (source tricky) |

Ask the instructor whether synthetic local messages count toward the 50 local messages. If not, we need 50 real ones.

### 6.2 UCI file

- The collection is one text file named `SMSSpamCollection`, tab-separated, no header. Each line is the label (`ham` or `spam`), a tab, then the message.
- Put it at `data/raw/uci/SMSSpamCollection`. `download_uci()` tries these URLs in order (neither was confirmed working when this file was written): `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` then `http://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip`. It uses only the standard library (`urllib`, `zipfile`).
- If both fail, raise an error that tells the user to download the zip from `https://archive.ics.uci.edu/dataset/228/sms+spam+collection`, unzip it, and put `SMSSpamCollection` in `data/raw/uci/`.
- Read with utf-8, fall back to latin-1 if utf-8 fails.
- Sanity check: 5,574 rows before cleaning. Print counts before and after removing duplicates and missing values.

### 6.3 Shared dataset format

Every dataset in `data/local/` and every DataFrame in code uses columns: `id,text,label,source,language`
- `id`: `make_id(text)` of the anonymised text (see below). Never a phone number.
- `label`: `spam` or `ham`
- `source`: `uci`, `local`, `synthetic`, `synthetic_test` or `tricky`
- `language`: `en`, `roman_ur` or `mixed`

Inside models and metrics, labels are numbers (`LABEL_TO_INT`): ham 0, spam 1.

`normalise_text(text)`: lowercase, strip, collapse all whitespace to single spaces. `make_id(text)`: first 12 hex characters of the SHA-1 of `normalise_text(text)` as utf-8. Duplicates are found by the same normalised text. Both functions live in `load_uci.py` and are imported by the others.

### 6.4 Getting the local messages

1. Real web messages: the verified Perplexity rows (about 16 spam, source `local`). Ayan checks the links of run R1, Ali checks R2 and R4. Rows not confirmed at their link are deleted.
2. Synthetic messages from GPT with web search (Appendix A2), three runs, each in a new chat:
   - Run A, source `synthetic`: 40 spam and 20 ham. Training only.
   - Run B, source `synthetic_test`: 12 ham. Test only.
   - Run C, source `tricky`: 25 ham that look suspicious. E7 only.
3. Every member (Shadan included) rewrites 10 run A messages in their own words, so the set is not one model's style.
4. Run `anonymise_file` on all files, then Azeem reads every message by hand and saves `data/private/reviewed_messages.csv` with columns `text,label,source,language`, plus `reviewed_sources.csv` for the web rows. He sends both to Ayan privately.
5. Ayan runs `build_local_file`. `local_messages.csv` gets sources local, synthetic and synthetic_test. `tricky_messages.csv` gets tricky. He first deletes any run B or C message that is nearly the same as a run A message.

### 6.5 Anonymisation

- `anonymise()` replaces phone numbers with `<PHONE>`, links with `<URL>`, emails with `<EMAIL>`, long ID-like digit strings with `<ID>`.
- Phones: `+92`, `0092`, `03xx` mobile and `0xx` landline formats, with or without spaces and dashes.
- IDs: CNIC (13 digits with or without dashes), IBAN like `PK` followed by digits and letters, any other digit string of 9 or more digits.
- Links: `http`, `https`, `www.`, and bare domains with a path, including short links such as `bit.ly`.
- Short codes of 6 digits or fewer (for example "send to 8300") are kept, because they are spam clues. The SMS cleaner turns them into `<NUM>`.
- Names cannot be found reliably by code. If a name remains after the code, the reviewer replaces it by hand with `<NAME>`. The search prompt also asks for `<NAME>`.
- Checklist: `docs/anonymisation_checklist.md`.

### 6.6 Splits

- UCI: remove duplicates and missing values first (using `normalise_text`), then stratified 70 / 15 / 15 into train, validation and test with `RANDOM_SEED`.
- Local data is split by `source`, not randomly. `local_train` is all `synthetic` rows. `local_holdout` is all `local` rows plus all `synthetic_test` rows. The holdout needs at least 6 spam and 6 ham (`MIN_HOLDOUT_PER_CLASS`), otherwise stop and tell the lead. `LOCAL_TEST_SIZE` is no longer used.
- No message may be in two splits, including near-duplicates between train and holdout or tricky.
- Tricky messages stay separate. They are never in any training set, validation set or holdout.
- Also check that no normalised message appears in two splits, including near-duplicate templates.
- Save all IDs in `data/splits/split_ids.json`. `save_splits` also writes `results/tables/data_summary.csv` with counts per source, label and split, and original vs cleaned counts, for the Dataset section.
- Oversampling touches the training split only.

### 6.7 Keys returned by `load_splits()`

`uci_train`, `uci_val`, `uci_test`, `local_train`, `local_holdout` (each a DataFrame in the shared format). Tricky messages come from `load_tricky()`.

### 6.8 Final training data

The final model is trained on `uci_train + local_train` (UCI plus synthetic run A). It never sees `uci_val`, `uci_test`, `local_holdout` (real web spam plus run B ham) or tricky messages. Experiments E1 and E2 measure what the local training messages add.



## 7. Text and features

### 7.1 Two cleaners (both are compared in E5)

Placeholders: `<PHONE>`, `<URL>`, `<EMAIL>`, `<ID>`, `<NAME>`, `<NUM>`.

`clean_simple(text) -> list[str]` (matches the teacher's description): lowercase, replace everything that is not a letter or whitespace with a space, split. Digits and symbols disappear, and `<PHONE>` becomes the word `phone`.

`clean_sms(text) -> list[str]` (SMS-aware):
1. Normalise unicode (NFKC).
2. Map any raw phone number, link, email or long ID that is still in the text (UCI messages have many) to the same placeholders, using the same patterns as `privacy.py` (import them).
3. Keep placeholders as uppercase tokens. Lowercase everything else.
4. Turn digit strings into `<NUM>`. Words that mix letters and digits (like `4u`) stay as lowercase words.
5. Keep currency symbols (`$`, `£`, `€`, `₨`) and the word `rs` as tokens.
6. Tokens are word characters with inner apostrophes. Other punctuation is dropped.
7. No stop-word removal, no stemming. OTP messages keep their words (`otp`, `code`) and a `<NUM>` for the code.

The same cleaner must be used for training, experiments and the demo. `DEFAULT_CLEANER` is `sms`. The final choice comes from E5.

### 7.2 Vectorizer

- `get_cleaner(name)` returns `clean_simple` or `clean_sms`.
- `build_vectorizer(kind, cleaner)` wraps Scikit-learn `CountVectorizer` (`bow`) or `TfidfVectorizer` (`tfidf`) with the chosen cleaner as `analyzer`. Unigrams, `min_df=1`, default TF-IDF settings.
- The analyzer must be the module-level function itself, never a lambda or inner function. I tested this: a lambda fails to save with joblib (`PicklingError`), a module-level function saves and reloads.
- Fit on training text only. Words not seen in training are ignored at inference.

## 8. Models

### 8.1 Scratch Multinomial Naive Bayes (SH)

No sklearn classifier in this file. Use NumPy and SciPy only.

For class c in {ham, spam}, vocabulary V, N(c,w) = count of word w in class c, N(c) = total word count in class c:
- Prior: P(c) = messages in c / all training messages
- Word chance with Laplace smoothing: P(w|c) = (N(c,w) + alpha) / (N(c) + alpha * |V|), alpha = 1 at first
- Message score: S(c,x) = log P(c) + sum over words of count(w,x) * log P(w|c)
- Predict the class with the larger score
- Probabilities: normalise the two scores with log-sum-exp

Details: accept scipy sparse matrices; reject negative values (TF-IDF is fine); class order is fixed: index 0 ham, index 1 spam; work in logs; the same input always gives the same output; an empty message uses the prior only. Attribute names mirror Scikit-learn: `classes_` = [0, 1], `class_log_prior_` shape (2,), `feature_log_prob_` shape (2, V) with row 0 ham and row 1 spam. `predict_proba` returns shape (n, 2) with columns [ham, spam].

### 8.2 Baselines (AY)

- Scikit-learn `MultinomialNB` on BoW and on TF-IDF (separate runs)
- `LogisticRegression` on TF-IDF and on BoW, `max_iter=1000`, `random_state=RANDOM_SEED`
- Settings are chosen on `uci_val` only: alpha from `ALPHA_GRID`, C from `LOGREG_C_GRID`.

### 8.3 Imbalance (AZ)

- `none`: no change
- `class_weight`: `class_weight="balanced"` for Logistic Regression only. For the two Naive Bayes models it raises `ValueError`.
- `oversample`: random oversampling of spam rows in the training matrix until classes match, with `RANDOM_SEED`. The vectorizer is fitted on the original training texts first, then rows are oversampled. Training split only.

Keep each treatment separate so results compare fairly. Do not mix in threshold changes.

### 8.4 One shared way to train (so experiments agree)

`fit_pipeline(train_df, cleaner, features, model_type, params, imbalance, seed)` in `baselines.py` is the only place that does: get cleaner, build vectorizer, fit on train texts, transform, apply imbalance, build model, fit model. It returns a dict with keys `cleaner, features, vectorizer, model, model_type, params`. `predict_df(pipeline, df)` returns `(labels, spam_scores)` with `labels` 0 or 1 using `THRESHOLD` on the spam score. Every experiment, the freeze script and the app use these. Nobody writes their own training loop.

### 8.5 Choosing and freezing the final model (SH)

- Use `uci_val` results from E3, E4 and E5 only.
- Rule: highest spam F1. Ties: higher spam precision, then fewer false positives, then the simpler model (`scratch_nb`, then `sklearn_nb`, then `logreg`).
- `freeze_final_model.py` prints the ranked candidates and the pick and asks `Type yes to freeze:`. After `yes` it:
  1. writes the choice to `results/tables/final_model_choice.csv`
  2. writes `artifacts/final/final_config.json`
  3. trains the final model on `uci_train + local_train` and saves `artifacts/final/bundle.joblib`
  4. evaluates the final model, and the best setting of each model type from E3 retrained on the same data, on `uci_test` once, writes `results/tables/final_test_metrics.csv` and `results/figures/final_confusion_matrix.png`
- Never tune after this step.
- Threshold stays 0.5. There is no threshold tuning.

## 9. Interfaces (final signatures)

Existing function names and positional parameters from the first scaffold stay valid. Everything new is additive.

```
spamdetect/config.py
    constants listed in section 5.5

spamdetect/data/load_uci.py
    UCI_URLS: list of str
    normalise_text(text: str) -> str
    make_id(text: str) -> str
    download_uci() -> Path
    load_uci() -> DataFrame

spamdetect/data/merge_local.py
    build_local_file(reviewed_path, out_local=None, out_tricky=None) -> tuple[DataFrame, DataFrame]
    load_local() -> DataFrame
    load_tricky() -> DataFrame

spamdetect/data/privacy.py
    PLACEHOLDERS
    anonymise(text: str) -> str
    anonymise_file(in_path, out_path) -> None
        reads a CSV with a text column, writes the same columns with text anonymised

spamdetect/data/splits.py
    make_splits(uci_df, local_df) -> dict
    save_splits(splits: dict) -> None
    load_splits() -> dict

spamdetect/text/simple_cleaner.py
    clean_simple(text: str) -> list[str]

spamdetect/text/sms_cleaner.py
    clean_sms(text: str) -> list[str]

spamdetect/text/vectorize.py
    get_cleaner(name: str)
    build_vectorizer(kind: str, cleaner: str)
        kind in {"bow", "tfidf"}, cleaner in {"simple", "sms"}
        object has fit, transform, fit_transform, vocabulary_
        transform returns scipy CSR

spamdetect/models/naive_bayes.py
    class MultinomialNaiveBayes(alpha: float = 1.0)
        fit(X, y) -> self
        predict(X) -> ndarray of 0/1
        predict_proba(X) -> ndarray (n, 2), columns [ham, spam]
        classes_, class_log_prior_, feature_log_prob_

spamdetect/models/baselines.py
    build_sklearn_nb(alpha: float = 1.0)
    build_logreg(class_weight=None, C: float = 1.0)
    build_model(model_type: str, params: dict | None = None, class_weight=None)
    fit_pipeline(train_df, cleaner, features, model_type, params=None, imbalance="none", seed=RANDOM_SEED) -> dict
    predict_df(pipeline: dict, df) -> tuple[ndarray, ndarray]

spamdetect/models/imbalance.py
    oversample(X, y, seed: int) -> tuple
    compute_class_weights(y) -> dict
        balanced formula: n_samples / (2 * count of class)

spamdetect/models/model_io.py
    save_bundle(path, cleaner, vectorizer, model, model_type=None, config=None) -> None
    load_bundle(path=FINAL_BUNDLE_PATH) -> dict
        bundle keys: cleaner (str), features (str), vectorizer, model, model_type (str), config (dict)
        model_type and features are inferred from the objects when not given
        if the file is missing, raise FileNotFoundError with the setup steps

spamdetect/evaluation/metrics.py
    compute_metrics(y_true, y_pred) -> dict
        keys: accuracy, precision, recall, f1, macro_f1, fpr,
              tp, fp, tn, fn, n_ham, n_spam, confusion_matrix
        spam is the positive class
        precision, recall, f1 and fpr return 0.0 when the denominator is zero

spamdetect/evaluation/results_io.py
    save_table(df, name: str) -> Path
        saves results/tables/<name>.csv
    save_figure(fig, name: str) -> Path
        saves results/figures/<name>.png at 200 dpi
    metrics_row(experiment, split, cleaner, features, model, params, imbalance, metrics, seconds) -> dict
    save_final_config(cfg: dict) -> Path
    load_final_config() -> dict

spamdetect/explain/token_evidence.py
    explain_message(bundle: dict, text: str, top_k: int = 10) -> dict
        keys: label, spam_probability, spam_words, ham_words
        spam_words and ham_words are lists of (token, contribution), largest size first
        contribution is positive for spam evidence and negative for ham evidence

spamdetect/bonus/roman_urdu.py
    normalise_roman_urdu(text: str) -> str

spamdetect/bonus/distilbert_model.py
    train_distilbert(train_df, val_df) -> object
    predict_distilbert(model, texts) -> ndarray

app/why_panel.py
    render(explanation: dict | None = None) -> None

app/compare_tab.py
    render() -> None

app/info_panels.py
    MAX_INPUT_CHARS (imported from config)
    SAMPLES
    validate_input(text: str) -> str | None
    render_safety() -> None
    render_about() -> None
    render() -> None
        shows safety then about, kept for the first scaffold
```

### 9.1 Contracts

Results table columns (every experiment table): `experiment, split, cleaner, features, model, params, imbalance, n_ham, n_spam, precision, recall, f1, macro_f1, fp, fn, seconds`. One experiment may add extra columns (E5 adds `vocab_size`). `params` is a short string like `alpha=1.0`.

Fixed names: models `scratch_nb`, `sklearn_nb`, `logreg`. Cleaners `simple`, `sms`. Features `bow`, `tfidf`. Imbalance `none`, `class_weight`, `oversample`. Splits `uci_train`, `uci_val`, `uci_test`, `local_train`, `local_holdout`, `tricky`.

Table files in `results/tables/`: `data_summary`, `e1_e2_uci_vs_local`, `e3_compare_models`, `e4_imbalance`, `e5_bow_vs_tfidf`, `e6_spammy_words`, `e7_tricky_messages`, `e7_summary`, `final_model_choice`, `final_test_metrics`.

Figure files in `results/figures/`: `e1_e2_confusion`, `e3_model_comparison`, `e4_imbalance`, `e5_bow_vs_tfidf`, `e6_spammy_words`, `final_confusion_matrix`.

`final_config.json` keys: `cleaner, features, model_type, model_params, imbalance, threshold, trained_on, seed, selected_on`. Example values: `trained_on` is `uci_train+local_train`, `selected_on` is `uci_val`.

Explanation formulas:
- Naive Bayes (`scratch_nb` and `sklearn_nb`): each word adds `count(w,x) * (feature_log_prob_[1, j] - feature_log_prob_[0, j])`. The prior ratio is a separate starting term and is not shown as a word.
- Logistic Regression: `coef_[0, j] * x[j]`, where x is the TF-IDF or count value. The intercept is separate.
- Show words from this message only, not global top words.
- `spam_probability` is the model's spam score. Show it as "model spam score (not a guaranteed probability)". Never say "93% sure it is spam".

## 10. Experiments

Standard recipe for every experiment: load splits, call `fit_pipeline`, call `predict_df`, call `compute_metrics`, build rows with `metrics_row`, save with `save_table` and `save_figure`. Print the table at the end. Use `RANDOM_SEED`.

Order matters: E3, E4 and E5 use `uci_val` and come before the freeze. E1, E2, E6 and E7 come after the freeze and use the frozen config.

| ID | File | What it does | Saved table |
|---|---|---|---|
| E3 | e3_compare_models.py | On `uci_val` with the `sms` cleaner and no imbalance fix: `scratch_nb` + bow, `sklearn_nb` + bow, `logreg` + tfidf, `logreg` + bow. Tune alpha or C on the grids. Also print how often scratch and sklearn Naive Bayes predictions agree at alpha 1 | `e3_compare_models` |
| E4 | e4_imbalance.py | On `uci_val`: `scratch_nb` + bow with `none` vs `oversample`; `logreg` + tfidf with `none` vs `class_weight` vs `oversample`. Show false positives | `e4_imbalance` |
| E5 | e5_bow_vs_tfidf.py | On `uci_val` with `scratch_nb`: cleaner (`simple`, `sms`) times features (`bow`, `tfidf`), four rows, with `vocab_size` | `e5_bow_vs_tfidf` |
| E1 | e1_e2_uci_vs_local.py | Frozen config trained on `uci_train` only, tested on `local_holdout` and `uci_test` | `e1_e2_uci_vs_local` |
| E2 | e1_e2_uci_vs_local.py | Same config trained on `uci_train + local_train`, tested on the same two sets. Show whole-number error counts side by side with E1 | `e1_e2_uci_vs_local` |
| E6 | e6_spammy_words.py | From the frozen bundle: top `TOP_WORDS` spam words and top `TOP_WORDS` ham words. Naive Bayes score is the log-odds `feature_log_prob_[1] - [0]`, Logistic Regression score is the coefficient. Only words with at least `MIN_TOKEN_COUNT` occurrences in the final training data. Bar chart | `e6_spammy_words` |
| E7 | e7_tricky_messages.py | Run every tricky message through the frozen bundle. Save one row per message (id, predicted label, spam score) and a summary of false positives out of total and the false-positive rate. Do not report precision or F1 (all messages are ham, so they are undefined) | `e7_tricky_messages`, `e7_summary` |

E1 and E2 also report the holdout rows with `source=local` alone (real spam only, so recall only). E7 messages are synthetic and the report must say so.

The local holdout has only about 20 messages. Always show whole-number counts and the sample size. Do not claim improvement from tiny differences. Say so in the report.

Metric meaning: spam is the positive class. Precision = TP/(TP+FP). Recall = TP/(TP+FN). F1 = 2PR/(P+R). False-positive rate = FP/(FP+TN). Accuracy is extra only. Always include the confusion matrix and counts.

If E1 or E2 looks bad, that is a result. Report it and explain, do not tune on the holdout.

## 11. Demo app

Run with `streamlit run app/streamlit_app.py`. Load the bundle once with `st.cache_resource`. Set the page title to "SMS Spam Detector". Four tabs: Detector, Compare models, Safety, About.

Detector tab:
- Short note on limits, text box, character counter (`n / MAX_INPUT_CHARS`), Analyze button, sample buttons that fill the text box with `SAMPLES`
- `validate_input(text)` first. A returned message is shown as a warning and nothing else runs.
- Then `explain_message(bundle, text)`. Result card shows SPAM or HAM as words (not only colour), "Model spam score" with the "not a guaranteed probability" note, and the model type.
- `why_panel.render(explanation)` shows spam words and ham words with their size. If both lists are empty, show "No known words in this message."
- The typed message is not saved, logged or sent anywhere.

Compare tab: `compare_tab.render()` reads the saved tables and figures from `results/` and shows them. If a file is missing, show "Run experiments/<name>.py first." It shows only real saved numbers.

Safety tab: the model can be wrong, a real alert can be marked as spam, nothing is blocked or deleted, typed messages are not stored.

About tab: data sources and citations, models, privacy steps, limits, team names, repo link.

`validate_input`: reject empty or whitespace-only text with "Please type a message." and text longer than `MAX_INPUT_CHARS` with a length message. Return `None` when fine.

`SAMPLES`: 3 spam-like and 3 normal-like messages written by us, generic, no real numbers, names or links. The About tab says these are illustrative examples.

If `artifacts/final/bundle.joblib` is missing, show a clear error with the steps ("Run python experiments/freeze_final_model.py") and stop, never a stack trace.

## 12. Tasks in order

Follow the order inside each sprint. Needs use Jira keys. A task is done when "Done when" is true and its tests pass. Task keys already exist in Jira.

### Sprint 1: data, cleaning, models (8 to 12 Dec)

| # | Key | Owner | Task | Files | Needs | Done when |
|---|---|---|---|---|---|---|
| 1 | SCRUM-10 | SH | Push the scaffold, fix pyproject, write config constants, `results_io.py`, `.gitignore`, requirements | README.md, pyproject.toml, requirements.txt, .gitignore, spamdetect/config.py, spamdetect/evaluation/results_io.py | none | Repo on GitHub, everyone cloned, `pip install -e .` and `python -m pytest` pass, `save_table` and `save_figure` write real files |
| 2 | SCRUM-11 | SH | Run GPT runs A, B, C (Appendix A2), rewrite 10 run A messages, then anonymise all files | data/private/synthetic_A.csv, synthetic_B.csv, synthetic_C.csv | none (anonymise step needs SCRUM-17) | Three files saved, anonymised files sent to Azeem |
| 3 | SCRUM-13 | AY | Load UCI, check duplicates, missing values and labels, write data sources and citation | spamdetect/data/load_uci.py, docs/data_sources.md (UCI part) | SCRUM-10 | `load_uci()` returns the shared format with `source=uci`; counts before and after cleaning printed; `normalise_text` and `make_id` work; UCI cited |
| 4 | SCRUM-16 | AL | Write the anonymisation checklist | docs/anonymisation_checklist.md, data/README.md | none | Lists what to remove (phones, names, links, accounts, CNIC), how verification and manual review work |
| 5 | SCRUM-17 | AL | Write `anonymise()` and `anonymise_file()` | spamdetect/data/privacy.py, tests/test_privacy.py | SCRUM-16 | Phones, links, emails, long IDs replaced as in section 6.5; short codes kept; tests pass |
| 6 | SCRUM-26 | AL | Write the simple cleaner | spamdetect/text/simple_cleaner.py | SCRUM-10 | Behaves as in section 7.1 |
| 7 | SCRUM-12 | AY | Verify run R1 links, rewrite 10 run A messages | none | SCRUM-11 | Links checked, 10 messages rewritten, sent back to Shadan |
| 8 | SCRUM-15 | AL | Verify runs R2 and R4 links, rewrite 10 run A messages | none | SCRUM-11 | Same |
| 9 | SCRUM-18 | AZ | Rewrite 10 run A messages | none | SCRUM-11 | Same |
| 10 | SCRUM-19 | AZ | Manual review of all anonymised files, add `source` column | data/private/reviewed_messages.csv, reviewed_sources.csv | SCRUM-11 | Every message read by hand, both files sent to Ayan |
| 11 | SCRUM-14 | AY | Merge into local files, drop near-duplicates of run A from runs B and C | merge_local.py, data/local/*.csv, docs/data_sources.md | SCRUM-19, SCRUM-13 | Both CSV files written with the five `source` values, no private data |
| 12 | SCRUM-20 | AZ | Write the split code (UCI random, local by `source`) | splits.py, split_ids.json | SCRUM-13, SCRUM-14 | Section 6.6 rules met, `data_summary.csv` written |
| 13 | SCRUM-21 | AZ | Test the splits | tests/test_splits.py | SCRUM-20 | No overlap, same seed same split, duplicates checked, both classes in the holdout |
| 14 | SCRUM-27 | AL | Write the SMS-aware cleaner | spamdetect/text/sms_cleaner.py | SCRUM-17 | Behaves as in section 7.1 |
| 15 | SCRUM-28 | AL | Test both cleaners | tests/test_cleaners.py | SCRUM-26, SCRUM-27 | Links, OTPs, punctuation, empty text, Roman-Urdu words covered, made-up messages only |
| 16 | SCRUM-24 | AY | Write BoW and TF-IDF code | spamdetect/text/vectorize.py | SCRUM-26, SCRUM-27 | `get_cleaner` and `build_vectorizer` work for both kinds and cleaners, analyzers are module-level functions |
| 17 | SCRUM-22 | SH | Scratch Naive Bayes: training | spamdetect/models/naive_bayes.py | SCRUM-10 | `fit` computes priors and Laplace word chances as in section 8.1 |
| 18 | SCRUM-23 | SH | Scratch Naive Bayes: prediction | spamdetect/models/naive_bayes.py | SCRUM-22 | `predict` and `predict_proba` work with log scores, columns [ham, spam] |
| 19 | SCRUM-29 | AL | Write the metrics code and its tests | spamdetect/evaluation/metrics.py, tests/test_metrics.py | SCRUM-10 | All keys in section 9.1, divide-by-zero returns 0.0, tests pass |
| 20 | SCRUM-25 | AY | Write sklearn models, `build_model`, `fit_pipeline`, `predict_df` | spamdetect/models/baselines.py | SCRUM-23, SCRUM-24 | All three model types train through `fit_pipeline` on the same splits |
| 21 | SCRUM-30 | AZ | Test the scratch Naive Bayes | tests/test_naive_bayes.py | SCRUM-23 | Hand-calculated small example matches; predictions and probabilities match sklearn on the same matrix; unseen word and empty message tested |

### Sprint 2: experiments, final model, demo (13 to 17 Dec)

| # | Key | Owner | Task | Files | Needs | Done when |
|---|---|---|---|---|---|---|
| 1 | SCRUM-31 | AZ | Write the imbalance code | spamdetect/models/imbalance.py | SCRUM-24 | Oversampling and class weights work on training data only |
| 2 | SCRUM-36 | AY | Save and load the model bundle | spamdetect/models/model_io.py, tests/test_model_io.py | SCRUM-25 | Saved then loaded bundle gives identical predictions; missing file gives a clear error |
| 3 | SCRUM-35 | AY | E3: compare the models | experiments/e3_compare_models.py | SCRUM-25, SCRUM-29 | `e3_compare_models` table and `e3_model_comparison` figure saved |
| 4 | SCRUM-37 | AL | E5: cleaners and features | experiments/e5_bow_vs_tfidf.py | SCRUM-25, SCRUM-29 | `e5_bow_vs_tfidf` table (4 rows with `vocab_size`) and figure saved |
| 5 | SCRUM-39 | AZ | E4: imbalance methods | experiments/e4_imbalance.py | SCRUM-31, SCRUM-25, SCRUM-29 | `e4_imbalance` table and figure saved, false positives shown |
| 6 | SCRUM-33 | SH | Freeze the final model | experiments/freeze_final_model.py | SCRUM-35, SCRUM-37, SCRUM-39, SCRUM-36 | Section 8.5 steps done; choice, config, bundle, final test table and confusion matrix saved |
| 7 | SCRUM-32 | SH | E1 and E2: UCI only vs UCI + local | experiments/e1_e2_uci_vs_local.py | SCRUM-33 | `e1_e2_uci_vs_local` table and figure saved with whole-number counts |
| 8 | SCRUM-34 | SH | Write the "which words pushed it" code | spamdetect/explain/token_evidence.py | SCRUM-33 | `explain_message` works for all three model types and matches the model score |
| 9 | SCRUM-38 | AL | E6: most spammy words | experiments/e6_spammy_words.py | SCRUM-33 | `e6_spammy_words` table and bar chart saved |
| 10 | SCRUM-40 | AZ | E7: tricky messages | experiments/e7_tricky_messages.py | SCRUM-33, SCRUM-14 | `e7_tricky_messages` and `e7_summary` saved, plus a short plain explanation of each false positive |
| 11 | SCRUM-41 | AY | Build the Streamlit page | app/streamlit_app.py | SCRUM-33, SCRUM-34, SCRUM-36 | Detector tab as in section 11, runs from a clean install |
| 12 | SCRUM-42 | SH | Add the "Why?" panel | app/why_panel.py | SCRUM-34, SCRUM-41 | Shows spam and ham words, handles empty lists |
| 13 | SCRUM-43 | AL | Add the comparison tab | app/compare_tab.py | SCRUM-35, SCRUM-37, SCRUM-39, SCRUM-33, SCRUM-32 | Shows real saved results, friendly message when a file is missing |
| 14 | SCRUM-44 | AZ | Safety and About panels, input checks, samples | app/info_panels.py | SCRUM-41 | `validate_input`, `SAMPLES`, safety and about work as in section 11 |
| 15 | SCRUM-45 | SH | Set up the IEEE LaTeX report | report/main.tex, report/references.bib, empty headings in report/sections/ | none | Compiles in Overleaf, shared with all, follows section 13 |
| 16 | SCRUM-49 | AY | Write Dataset, Methodology and Implementation sections | report/sections/dataset.tex, methodology.tex, implementation.tex | SCRUM-33 | Describes data, splits, cleaning, features, models, imbalance, repo structure and app |
| 17 | SCRUM-52 | AL | Write Abstract, Introduction, Related Work | report/sections/abstract.tex, introduction.tex, related_work.tex | SCRUM-45 | Plain English, references added only for sources actually read |

### Sprint 3: finish (18 to 19 Dec)

| # | Key | Owner | Task | Files | Needs | Done when |
|---|---|---|---|---|---|---|
| 1 | SCRUM-57 | AZ | Write Experiments and Results section | report/sections/results.tex | SCRUM-32, 33, 35, 37, 38, 39, 40 | Real tables and plots with a plain explanation, honest about small holdout |
| 2 | SCRUM-46 | SH | Write Ethics and Conclusion | report/sections/ethics.tex, conclusion.tex | none | Covers privacy, false positives, bias, misuse, global and Pakistani context |
| 3 | SCRUM-50 | AY | Write the final README | README.md | SCRUM-41 | Install, run, tests, demo steps correct on a clean machine; exact package versions |
| 4 | SCRUM-51 | AY | Make the presentation slides | slides/ | SCRUM-57 | Problem, data, method, results, demo, ethics |
| 5 | SCRUM-47 | SH | Member contributions and AI-use declaration | report/sections/contributions.tex, docs/ai_use_declaration.md | git history, PR notes | Based on real commits and the "AI help used" lines |
| 6 | SCRUM-53 | AL | Clean install test and final zip | none (test only) | SCRUM-50 | Fresh environment runs tests and demo; zip made |
| 7 | SCRUM-54 | AL | Check no private data in Git | none (check only) | all | No raw messages, phones, names, links in repo or history |
| 8 | SCRUM-48, 55, 56, 58 | SH, AL, AY, AZ | Viva practice | none | all | Each member explains the whole project |

### Milestone documents (create these two Jira tasks, owner SH, do them as soon as dates are known)

- SCRUM-new-1, Proposal (`docs/proposal.md`, 1 to 2 pages): the problem and why it matters in Pakistan, data sources (UCI and public web messages), methods (BoW/TF-IDF, scratch Naive Bayes, sklearn comparison, imbalance, explanations), plan with the three sprints, roles of the four members.
- SCRUM-new-2, Progress review (`docs/progress_review.md`): what works now (data pipeline, scratch Naive Bayes, first E3 table), screenshots or table pasted from real runs, what is next.

### Optional bonus (only if everything above is stable by 17 Dec, not in Jira)

- AL: Roman-Urdu analysis in `bonus/roman_urdu.py`: lowercase, collapse repeated letters, a small dictionary of spelling variants written by the team, plus a result on the Roman-Urdu slice of the local data. Report sample size and uncertainty.
- AY: DistilBERT on Colab or Kaggle GPU in `bonus/distilbert_model.py` and `experiments/bonus_distilbert.py`. Defaults: `distilbert-base-uncased`, max length 128, 3 epochs, batch size 16, learning rate 2e-5, train on `uci_train + local_train`, early stopping on `uci_val`, test on `uci_test` and `local_holdout`. Note training time and compute. Baseline explanations stay the main ones.
- AZ: add the bonus results to the report. SH: review.

Cut order if late: DistilBERT, then Roman Urdu, then extras. Never cut: scratch Naive Bayes, local data, experiments, ethics, report.

### Each member's tasks in order

- SH: SCRUM-10, 11, 22, 23, 33, 32, 34, 42, 45, 46, 47, 48 (plus the two milestone documents)
- AY: SCRUM-13, 12, 14, 24, 25, 36, 35, 41, 49, 50, 51, 56
- AL: SCRUM-16, 17, 26, 15, 27, 28, 29, 37, 38, 43, 52, 53, 54, 55
- AZ: SCRUM-18, 19, 20, 21, 30, 31, 39, 40, 44, 57, 58

## 13. Report (IEEE, LaTeX)

- `main.tex`: `\documentclass[conference]{IEEEtran}`. Title: SMS Spam Detection for Pakistani Messages with a From-Scratch Naive Bayes. Four authors (names, Air University Islamabad, student ID placeholders).
- Section files are included in this order: abstract, introduction, related_work, dataset, methodology, implementation, results, ethics, conclusion. Then `\bibliographystyle{IEEEtran}` and `\bibliography{references}`. Then `contributions.tex` (the teacher lists Member Contributions after References).
- Figures: `\graphicspath{{../results/figures/}{figures/}}`. In Overleaf, upload the whole `report/` folder, and upload the PNGs that the report uses into a `figures/` folder there. Keep the final `.tex` files in Git.
- Length: 8 to 15 pages. Check the page count before submitting.
- Dataset section: UCI (with citation and licence), how the local messages were found (public web pages, AI-assisted search, every message checked against its source), counts from `data_summary.csv`, splits, anonymisation. Say the tricky messages are separate.
- Methodology: cleaners, vectorizers, Naive Bayes maths with the formulas from section 8.1, baselines, imbalance, selection rule.
- Implementation: repo structure, the shared `fit_pipeline`, tests, the app.
- Results: every table and figure comes from `results/`. State that the holdout is small. Include E1 to E7 and the final test table.
- Ethics: privacy (data from public pages, anonymised), false positives (blocking a real bank alert or OTP is costly), bias (English data vs Roman-Urdu and Pakistani wording), misuse (scammers studying the model), safety (no auto-block), both global and Pakistani context (fake Easypaisa and JazzCash prizes, BISP messages, loan apps).
- References: only add entries for sources actually used. Include UCI dataset, Almeida et al. 2011, scikit-learn (Pedregosa et al., JMLR 2011), NumPy, SciPy, pandas, matplotlib, Streamlit, DistilBERT (Sanh et al., 2019) only if used. Do not invent references.
- Declare AI help: AI tools were used for coding help and for finding public messages, and every member can explain all code.

## 14. Tests

Use only made-up messages in tests.

| File | Must check |
|---|---|
| test_privacy.py | Phones, links, emails, long IDs replaced; short codes kept; already clean text unchanged; empty text; mixed language |
| test_cleaners.py | Links, OTPs, punctuation, digits, empty text, Roman-Urdu words; placeholders kept by the SMS cleaner; same result at training and in the demo |
| test_metrics.py | Known small example; divide by zero gives 0.0 |
| test_splits.py | Same seed same split; no overlap between train and test; duplicates across splits; both classes in the holdout; error when the holdout cannot reach the minimum |
| test_naive_bayes.py | Hand-calculated example; unseen word; Laplace smoothing; probabilities sum to 1; empty message; matches sklearn on the same matrix |
| test_model_io.py | Saved and reloaded bundle predicts the same; explanation matches the score; missing file error |

Run with `python -m pytest`.

## 15. Git workflow and commands

- Never push to `main` directly. One branch per task: `ayan/scrum-24-vectorizer`.
- Start each task with `git pull origin main`.
- Small commits, message starts with the Jira key: `SCRUM-24: add vectorizer`. Each member commits from their own GitHub account.
- Before every commit run `git status` and check that nothing from `data/private/` or `.venv` is listed.
- Open a pull request to `main`. Shadan reviews and merges. Pull request text: what changed, test result, privacy check done, "AI help used".

Commands from the repo root (Windows):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m pytest
python experiments/e3_compare_models.py
streamlit run app/streamlit_app.py
```

In PowerShell, activate with `.venv\Scripts\Activate.ps1`. If PowerShell blocks it, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## 16. Colab and Kaggle

Only for the DistilBERT bonus or a teammate without a good laptop. Clone the repo with a personal access token typed through `getpass`, then `pip install -e .`. Never upload `data/private/`. Do not commit notebook outputs. Files are deleted when the session ends, so push before closing.

## 17. Main risks

| Risk | What to do |
|---|---|
| Search AI invents messages | Exact quote and URL for every row, three members verify, delete unconfirmed rows |
| Too few local messages or one class too small | Top-up searches, keep the holdout rules, state limits |
| Private data reaches Git or screenshots | Ignore rules, git status check, final check (SCRUM-54) |
| Data leakage or tuning on the holdout | `fit_pipeline` only, freeze before final tests |
| Small holdout looks better than it is | Whole-number counts, no big claims |
| Real alerts marked as spam | Tricky test, safety note, no auto-block |
| Scratch Naive Bayes is wrong but scores well | Hand example and sklearn match test |
| Sprint 1 already late | Merge to `main` often, follow the order, cut bonus first |

## 18. Viva: what each member must be able to explain

- The whole pipeline from raw message to prediction
- How Naive Bayes works and why we add 1 (Laplace)
- Why we compare with sklearn and what the parity test shows
- Why precision and recall matter more than accuracy here
- Why a good message marked as spam is a costly mistake
- Why train, validation, test and local holdout are separate, and what leakage is
- How the local messages were found, verified and anonymised
- How the "Why?" panel gets its words
- Their own files, plus a basic idea of everyone else's
- Two cross-training sessions: one in the middle of Sprint 2 and one before submission, each member explains another member's module.

## 19. Final checklist before submission

- [ ] `python -m pytest` passes on a fresh clone
- [ ] `streamlit run app/streamlit_app.py` works with the committed bundle
- [ ] All tables and figures in `results/` are from real runs
- [ ] No private data, tokens, phone numbers, names or links in the repo or history
- [ ] README has install and run steps with exact versions
- [ ] Report compiles, 8 to 15 pages, all sections, references, contributions, AI declaration
- [ ] GitHub link works, commits from all four members, zip made
- [ ] Slides ready, each member rehearsed the viva
- [ ] Jira tasks are updated

## Appendix A. Search prompt for real messages

Used only by Shadan, five times, changing only the TASK line. Search AIs can invent text, so every row needs an exact quote and a working link, and the team verifies each link.

```
I am a student building an SMS spam detector for Pakistan (university AI project). I need REAL examples taken from public web pages.

TASK: {TASK}

Rules:
1. Only include a message if its exact text appears on a public web page (news, PTA, banks, telecom and courier help pages, FIA/NCCIA, cyber-security blogs, forums). Copy the text exactly as written on the page. Never write, paraphrase, translate or improve a message. If you cannot find enough, return fewer rows and say so. Do not invent anything.
2. Every message must come from a different page or a clearly different wording. Do not repeat the same template.
3. Include Roman Urdu or mixed Urdu-English messages whenever the page has them.
4. If a message shows a private person's name, replace only the name with <NAME>. Change nothing else.
5. Output two CSV tables in separate code blocks.

messages.csv columns: row_id,text,label,kind,language
- label: spam or ham
- kind: local or tricky
- language: en, roman_ur or mixed
- row_id: use the run prefix given in the task plus a number, like R1-01

sources.csv columns: row_id,source_name,source_url,date_seen,exact_quote_confirmed
- Only include rows where the URL opens and the exact quote is confirmed (yes).
```

TASK lines:
1. `Find 15 spam/scam SMS about Easypaisa or JazzCash prizes, lotteries, and BISP/Ehsaas/Benazir money. label=spam, kind=local. Run prefix R1.`
2. `Find 15 spam/scam SMS about fake bank alerts, account blocking, card or KYC updates, and fake courier or customs fees. label=spam, kind=local. Run prefix R2.`
3. `Find 15 spam/scam SMS about loan apps, fake job offers, investment or crypto, WhatsApp verification code theft, and SIM block or PTA threats. label=spam, kind=local. Run prefix R3.`
4. `Find 15 spam/scam SMS pretending to be Jazz, Zong, Telenor or Ufone offers, and as many Roman-Urdu or mixed-language scam SMS as you can find. label=spam, kind=local. Run prefix R4.`
5. `Find 20 legitimate automated SMS from Pakistani services (telecom package and balance notices, appointment or university reminders, delivery updates) with label=ham, kind=local, and 25 legitimate bank debit/credit alerts, OTP codes, courier delivery updates and bill reminders from official sample or help pages with label=ham, kind=tricky. Run prefix R5.`

After each run: save the two tables as `data/private/shadan_rN_messages.csv` and `shadan_rN_sources.csv` (add the columns `verified,verified_by` to the sources file), send to the verifiers, and follow section 6.4.

## Appendix A2. Prompt for synthetic messages

Run three times, each in a new chat, changing only the TASK line.

```
I am a student building an SMS spam detector for Pakistan (university AI project). I need SYNTHETIC but realistic messages. They will be labelled synthetic in my report and never presented as real.

Step 1: Use web search to read public descriptions of how SMS look in Pakistan: PTA, FIA/NCCIA and bank scam advisories, news about Easypaisa/JazzCash, BISP/Ehsaas, fake bank alerts, loan apps, fake jobs, WhatsApp code theft and SIM-block scams. Also read official pages that show what legitimate bank alerts, OTPs, courier updates, telecom balance/package notices and bill reminders look like. Note typical wording, structure, length, urgency cues and language mix. Do not copy any sentence from a page.

Step 2: TASK: {TASK}

Rules:
1. No real phone numbers, names, links, account numbers or CNICs. Use <PHONE>, <URL>, <NAME>, <ID>. Amounts and short codes must be made up.
2. Use English, Roman Urdu and mixed Urdu-English naturally.
3. Vary a lot: length from 40 to 300 characters, different openings, different types, some typos, abbreviations or CAPS like real SMS. No two messages share a template.
4. Not all spam may contain a link. Include spam that only says call or reply. Include ham that contains <URL>.
5. Do not copy real messages from any page.
6. Output one CSV in a code block with columns: row_id,text,label,language,category,pattern_source_url
```

TASK lines:

- **Run A:** `Write 40 spam/scam messages (label=spam), at least 15 in Roman Urdu or mixed, and 20 legitimate automated messages (label=ham) from banks, telecoms, couriers, universities and utilities. row_id prefix A-.`
- **Run B:** `Write 12 legitimate automated messages (label=ham) from banks, telecoms, couriers, universities and utilities. Use styles and structures that are different from the most common templates. row_id prefix B-.`
- **Run C:** `Write 25 legitimate messages (label=ham) that look suspicious on purpose: bank debit/credit alerts, OTPs, delivery updates and bill reminders using words like urgent, verify, account, blocked or click. row_id prefix C-.`

Save them as `data/private/synthetic_A.csv`, `synthetic_B.csv` and `synthetic_C.csv`.

## Appendix B. Changes that touch code that may already exist

Rule: never delete or rename working code. Add parameters with defaults.

| File | Change |
|---|---|
| pyproject.toml | Add `[tool.setuptools.packages.find]` (section 5.1), then run `pip install -e .` again |
| .gitignore, requirements.txt | Replace with the content in sections 5.2 and 5.3 |
| spamdetect/config.py | Add every constant in section 5.5 that is missing |
| spamdetect/evaluation/results_io.py | Add `metrics_row`, `save_final_config`, `load_final_config` |
| spamdetect/evaluation/metrics.py | Return the extra keys `macro_f1, tp, fp, tn, fn, n_ham, n_spam` (the old keys stay) |
| spamdetect/data/load_uci.py | Add `UCI_URLS`, `normalise_text`, `make_id` |
| spamdetect/data/merge_local.py | Add `build_local_file`; it now writes both local CSV files |
| spamdetect/data/splits.py | `save_splits` also writes `data_summary.csv`; keys of the returned dict are in section 6.7 |
| spamdetect/text/vectorize.py | Add `get_cleaner` |
| spamdetect/models/baselines.py | Add `build_model`, `fit_pipeline`, `predict_df`; `build_logreg` gets an optional `C` |
| spamdetect/models/model_io.py | `save_bundle` gets optional `model_type` and `config`; `load_bundle` default path is `FINAL_BUNDLE_PATH`; bundle keys in section 9 |
| app/why_panel.py | `render` takes an optional `explanation` |
| app/info_panels.py | Add `validate_input`, `SAMPLES`, `render_safety`, `render_about`; keep `render()` |
| report/sections/implementation.tex | New file; add `\input` for it in `report/main.tex` |
| docs/proposal.md, docs/progress_review.md | New files |
| data/local/tricky_messages.csv | Owner changed to AY |
| spamdetect/data/splits.py | Local data split by `source` (section 6.6), not randomly |
| spamdetect/data/merge_local.py | `reviewed_messages.csv` has a `source` column; local file gets local, synthetic, synthetic_test; tricky file gets tricky |
| spamdetect/config.py | `LOCAL_TEST_SIZE` is unused; keep the constant |

## Appendix C. Glossary

- **Spam / ham:** unwanted or scam message / normal message.
- **Bag-of-Words:** a message turned into numbers by counting each word.
- **TF-IDF:** like Bag-of-Words, but rare meaningful words weigh more than common ones.
- **Naive Bayes:** a method that multiplies how often each word appears in spam versus ham to score a message.
- **Laplace smoothing:** adding 1 to every word count so a word never seen in one class does not give zero chance.
- **Logistic Regression:** a classifier that gives each word a weight and adds them up.
- **Class imbalance:** far more ham than spam, so a model can look good by always guessing ham.
- **Precision / recall / F1:** of messages called spam how many were spam / of all spam how much we caught / one number balancing both.
- **False positive:** a good message wrongly marked as spam.
- **Data leakage:** letting test information influence training or choices, which makes results look better than they are.
- **Holdout:** messages locked away and used only for the final test.
- **Vectorizer:** the object that turns text into number rows, learned from training data only.
- **Bundle:** one saved file holding the cleaner name, vectorizer and model so the app uses exactly what was trained.
- **Stub:** a function with the right name and inputs that only raises `NotImplementedError` until someone writes it.
- **Placeholder:** a marker like `<PHONE>` that replaces private or variable text.
