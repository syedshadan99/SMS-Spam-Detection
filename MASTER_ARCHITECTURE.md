# MASTER_ARCHITECTURE.md

Group 12, SMS Spam Detection System. CS-344L Artificial Intelligence Lab, Air University Islamabad, Fall 2026.

This is the single source of truth for the repo. It replaces PROJECT_CONTEXT.md (delete that file after adding this one). If this file and the code disagree, this file wins for design, and the agent must report the difference.

## 0. How to use this file

Each member opens the repo in their IDE, starts the coding agent, and gives this prompt:

```
Read MASTER_ARCHITECTURE.md fully. I am <NAME>. Check the repo, find my next unfinished task in section 12, and work on it by the agent protocol in section 1.
```

## 1. Agent protocol

1. Read this whole file before doing anything.
2. If the member did not say who they are (Shadan, Ayan, Ali, Azeem), ask.
3. Open section 12 and take that member's tasks in order. A task is not done if its files still contain only stubs that raise `NotImplementedError`, or its tests are skipped.
4. Check the "Needs" column. If a needed task is not done, say so and offer the next task that does not depend on it.
5. Before changing any file, tell the member in a few lines: task key, files you will change, what you will write, and which tests you will run. Wait for "go".
6. Change only the files named for that task. No extra files, folders, packages or dependencies. Never edit another member's file. If an interface must change, tell the member to talk to the file's owner.
7. Code has no comments and no docstrings.
8. Use plain, simple Python that a student can explain in a viva. No clever tricks.
9. Run the task's tests and show the result. Never invent numbers. Every number in results, report or app must come from a real run.
10. After the work, explain in 5 to 8 plain lines what the code does and what the member must be ready to explain in the viva.
11. Give the branch name, commit message and pull request text. The pull request text must include a line "AI help used: yes/no, what for". Shadan collects these for the AI-use declaration.
12. Do not run `git push`. The member pushes.

## 2. Project in simple words

A program that reads an SMS and says `spam` (scam, junk) or `ham` (normal). It learns from labelled messages. Our own Naive Bayes counts how often each word appears in spam and in ham, then scores a new message. We compare it with Scikit-learn models, test it on Pakistani messages, explain its decisions, and show a demo.

Success is not a high accuracy number. Success is: a correct from-scratch Naive Bayes, fair experiments without data leakage, honest results, a demo that explains itself, and every member able to defend the project in the viva.

Team: Shadan (lead, SH), Ayan (AY), Ali Imran (AL), Azeem (AZ).
Own target: finish by 19 Dec 2026. Official due date: 21 Dec 2026.
Tracking: Jira project SCRUM. Python 3.10 or newer (team has 3.13).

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
- Report of 8 to 15 pages, IEEE conference template, written in LaTeX. Sections: Abstract, Introduction and Problem Statement, Related Work, Dataset, Methodology, Implementation, Experiments and Results, Ethical Considerations, Conclusion and Future Work, References, Member Contributions

Rules:
- Copied code or projects means an F. Cite every dataset, library and source.
- AI tool use must be declared in the report. Every member must still explain all the code.
- Marks: Implementation 30, Demo/presentation/viva 20 (individual), Progress review 15, Evaluation 15, Proposal 10, Report 10.

Our extra features:
- "Why?" panel: shows which words pushed the message toward spam or ham
- Tricky-messages test: real bank alerts, OTPs and deliveries that look like spam

Non-goals: reading real phone SMS, phone permissions, auto-blocking, user accounts, microservices.

## 4. Rules for everyone

1. Never put private data in Git. `data/private/` is ignored. Only anonymised files go in `data/local/`.
2. No tokens, passwords, real phone numbers, names or links anywhere in the repo, screenshots or report.
3. One owner per file. Only the owner edits it.
4. Shared files (`config.py`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `README.md`, this file) change only through a pull request that Shadan approves.
5. Random seed is always `RANDOM_SEED` from `spamdetect/config.py`.
6. Fit cleaners, vectorizers, models, thresholds and any tuning on training data only (validation for choosing). Never fit on test, local holdout or tricky data.
7. The local holdout and tricky messages are never used for tuning. Do not look at individual holdout errors until the final model is frozen.
8. Predictions are decision support. The app never deletes or blocks anything.
9. Only load model files made by our own team. Never load a downloaded joblib file.

## 5. Final repository structure

Owner codes: SH Shadan, AY Ayan, AL Ali, AZ Azeem. The structure is final. Do not rename or move anything.

```
sms-spam-detection/
├── README.md                              SH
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

Exceptions to the owner rule, both by pull request approved by Shadan:
- AY writes the final `README.md` (SCRUM-50).
- SH also writes `config.py` constants and `results_io.py` early, because everyone needs them (inside SCRUM-10).

## 6. Data

### 6.1 Folders

| Folder | Contents | In Git? |
|---|---|---|
| `data/raw/uci/` | UCI SMS Spam Collection (5,574 English messages) | No, downloaded by `load_uci.py` |
| `data/private/` | Each member's raw collected messages | Never |
| `data/local/` | Anonymised and reviewed local and tricky messages | Yes |
| `data/processed/` | Generated files | No |
| `data/splits/` | Saved split IDs | Yes |

### 6.2 Raw private files (not in Git)

`data/private/<name>_messages.csv` with columns `text,label,kind,language`.
- `label`: `spam` or `ham`
- `kind`: `local` or `tricky`
- `language`: `en`, `roman_ur` or `mixed`

Each member collects about 15 local messages (about 10 spam, 5 ham) and 6 tricky normal messages (bank alerts, OTPs, deliveries). Tricky messages are always `ham`.

### 6.3 Shared dataset format

Every dataset in `data/local/` and every DataFrame in code uses columns: `id,text,label,source,language`
- `id`: short hash of the cleaned text. Never a phone number.
- `label`: `spam` or `ham`
- `source`: `uci`, `local` or `tricky`
- `language`: `en`, `roman_ur` or `mixed`

Inside models and metrics, labels are numbers: `1` = spam, `0` = ham.

### 6.4 Anonymisation

- `anonymise()` replaces phone numbers with `<PHONE>`, links with `<URL>`, emails with `<EMAIL>`, long ID-like digit strings (account, CNIC) with `<ID>`.
- Names are not found reliably by code. A second member checks every message by hand and signs off in the pull request.
- Label disagreements are noted, not silently decided.
- Checklist lives in `docs/anonymisation_checklist.md`.

### 6.5 Splits

- UCI: normalise and remove duplicates first, then stratified 70 / 15 / 15 into train, validation and test, with `RANDOM_SEED`.
- Local: keep `LOCAL_TEST_SIZE = 20` messages as the local holdout, stratified by label where possible. The rest can be used for training.
- Tricky messages are separate. They are never in any training set.
- Save all IDs in `data/splits/split_ids.json`. Record counts and spam/ham distribution before and after cleaning.
- Check near-duplicate templates across splits.
- Oversampling touches the training split only.

### 6.6 Dataset keys returned by `load_splits()`

`uci_train`, `uci_val`, `uci_test`, `local_train`, `local_holdout` (each a DataFrame in the shared format). Tricky messages come from `load_tricky()`.

## 7. Text and features

### 7.1 Two cleaners (compared in the project)

`clean_simple(text)` (matches the teacher's description): lowercase, remove symbols and numbers, split into words.

`clean_sms(text)` (safer for SMS): lowercase, keep these as tokens:
- `<PHONE>`, `<URL>`, `<EMAIL>`, `<ID>` placeholders, and raw phone numbers or links that appear in UCI are mapped to the same placeholders
- digit strings become `<NUM>`
- currency marks (rs, $, £) stay as tokens
- OTP-style messages stay recognisable
- no unconditional stop-word removal

The same cleaner must be used for training, experiments and the demo. Both are tested. The choice is justified with validation results.

### 7.2 Vectorizer

`build_vectorizer(kind, cleaner)` wraps the Scikit-learn CountVectorizer (`bow`) or TfidfVectorizer (`tfidf`), using the chosen cleaner as the analyzer. Unigrams, `min_df=1`. It is fitted on training text only. Unknown words at inference are ignored.

## 8. Models

### 8.1 Scratch Multinomial Naive Bayes (SH)

No sklearn classifier in this file. Use NumPy and SciPy only.

For class c in {ham, spam}, vocabulary V, N(c,w) = count of word w in class c, N(c) = total word count in class c:
- Prior: P(c) = messages in c / all training messages
- Word chance with Laplace smoothing: P(w|c) = (N(c,w) + alpha) / (N(c) + alpha * |V|), alpha = 1 at first
- Message score: S(c,x) = log P(c) + sum over words of count(w,x) * log P(w|c)
- Predict the class with the larger score
- Probabilities: normalise the two scores with log-sum-exp

Details: accept sparse matrices; check X >= 0 (TF-IDF values are fine, only negatives are rejected); fixed class order; work in logs to avoid underflow; ties give the same result every time; empty message uses the prior only.

### 8.2 Baselines (AY)

- Scikit-learn MultinomialNB on BoW and on TF-IDF (separate runs)
- Logistic Regression on TF-IDF, `max_iter` high enough to converge, fixed seed
- Tune alpha and similar settings on validation only

### 8.3 Imbalance (AZ)

- Baseline: no change
- Treatment A: `class_weight="balanced"` for Logistic Regression only (not for MultinomialNB)
- Treatment B: random oversampling of spam in the training split only

Keep each treatment separate so results can be compared fairly. Do not mix in threshold changes.

### 8.4 Choosing the final model (SH)

Use validation results only. Main measure: spam F1, together with spam precision and false positives. If close, pick the simpler, more explainable model. Write the decision to `results/tables/final_model_choice.csv` before looking at test, local holdout or tricky results. Never tune on those.

## 9. Interfaces (final signatures)

```
spamdetect/config.py
    RANDOM_SEED = 42
    PROJECT_ROOT, DATA_DIR, RESULTS_DIR, ARTIFACTS_DIR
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
        object has fit(texts), transform(texts), fit_transform(texts),
        vocabulary_ (token -> column); transform returns scipy CSR

spamdetect/models/naive_bayes.py
    class MultinomialNaiveBayes(alpha: float = 1.0)
        fit(X, y) -> self
        predict(X) -> ndarray
        predict_proba(X) -> ndarray, shape (n, 2)
        class_log_prior_, feature_log_prob_ (2 x vocabulary size)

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
        keys: accuracy, precision, recall, f1, macro_f1, fpr,
              tp, fp, tn, fn, n_ham, n_spam, confusion_matrix

spamdetect/evaluation/results_io.py
    save_table(df, name: str) -> Path
    save_figure(fig, name: str) -> Path

spamdetect/explain/token_evidence.py
    explain_message(bundle: dict, text: str, top_k: int = 10) -> dict
        keys: label, spam_probability, spam_words, ham_words
        spam_words and ham_words: lists of (token, contribution), largest first

spamdetect/bonus/roman_urdu.py
    normalise_roman_urdu(text: str) -> str

spamdetect/bonus/distilbert_model.py
    train_distilbert(train_df, val_df) -> object
    predict_distilbert(model, texts) -> ndarray

app/why_panel.py
    render(explanation: dict) -> None

app/compare_tab.py
    render() -> None

app/info_panels.py
    MAX_INPUT_CHARS = 2000
    SAMPLES: list of sample messages without real personal data
    validate_input(text: str) -> str | None
    render_safety() -> None
    render_about() -> None
```

Each file in `experiments/` has one `main()` and an `if __name__ == "__main__"` block. If a stub in the repo differs from the signatures above, the task owner updates the stub to match this file and tells the callers.

Explanations:
- Naive Bayes: each word in the message adds count(w,x) * [log P(w|spam) - log P(w|ham)] to the spam-vs-ham score. The prior ratio is a separate starting term. Show positive and negative words from this message, not only global top words.
- Logistic Regression: coefficient times feature value, with the intercept separate.
- Label the number "model spam score (not a guaranteed probability)". Never say "93% sure it is spam".

## 10. Experiments

| ID | File | Question | What to save |
|---|---|---|---|
| E1 | e1_e2_uci_vs_local.py | Train on UCI only, test on the 20 local holdout: does English data work for Pakistani messages? | Spam precision, recall, F1, FP and FN counts, sample sizes |
| E2 | e1_e2_uci_vs_local.py | Train on UCI + local training messages, test on the same holdout | Side-by-side with E1 and confusion matrix |
| E3 | e3_compare_models.py | Scratch NB vs sklearn NB vs Logistic Regression, same split and features | Precision, recall, F1, macro F1, time |
| E4 | e4_imbalance.py | No fix vs class weights vs oversampling | Per-class metrics and false-positive trade-off |
| E5 | e5_bow_vs_tfidf.py | Bag-of-Words vs TF-IDF with the same model | Vocabulary size, F1 |
| E6 | e6_spammy_words.py | Most spam-indicating words | Table and bar chart (NB log-odds, LR coefficients) |
| E7 | e7_tricky_messages.py | Wrongly flagged bank alerts, OTPs, deliveries | False positives out of total, case-by-case notes without private details |
| E8 bonus | bonus_distilbert.py | Roman Urdu and DistilBERT, separately | Same protocol, plus compute note |

Order matters: E3, E4, E5 use validation data and come before the model is frozen. E1, E2, E6 and E7 come after the freeze.

Results table columns: `experiment, split, cleaner, features, model, imbalance, n_ham, n_spam, precision, recall, f1, macro_f1, fp, fn, seconds`

Metric meaning: spam is the positive class. Precision = TP/(TP+FP). Recall = TP/(TP+FN). F1 = 2PR/(P+R). False-positive rate = FP/(FP+TN). Handle divide-by-zero. Accuracy is extra only. Always show the confusion matrix and counts.

The local holdout has only about 20 messages, so show whole-number error counts and sample size, and do not claim strong improvement from tiny differences.

Tables go to `results/tables/`, plots to `results/figures/`.

## 11. Demo app

Run with `streamlit run app/streamlit_app.py`. Load the saved model once (`st.cache_resource`).

- Detector: title, short limitation note, text box with character counter, Analyze button, sample messages
- Result card: SPAM or HAM as text (not only colour), model spam score, model name
- "Why?" panel: words pushing toward spam and toward ham with size; message if no known words
- Compare tab: table and chart from real saved results only
- Safety panel: false-positive warning, no auto-block, typed messages are not saved
- About panel: data, model, privacy, ethics, limits, team
- Empty or whitespace input shows a friendly message. Input over `MAX_INPUT_CHARS` is rejected. Missing model file shows setup steps, not an error trace.

## 12. Tasks in order

Follow the order inside each sprint. Dates may move, order and "Needs" do not. Work for a task is done when "Done when" is true and its tests pass.

### Sprint 1: data, cleaning, models (target 8 to 12 Dec)

| # | Key | Owner | Task | Files | Needs | Done when |
|---|---|---|---|---|---|---|
| 1 | SCRUM-10 | SH | Push the scaffold, add members, write `config.py` constants and `results_io.py` | README.md, spamdetect/config.py, spamdetect/evaluation/results_io.py | none | Repo on GitHub, everyone cloned, `save_table` and `save_figure` write real files |
| 2 | SCRUM-11 | SH | Collect and label own local messages | data/private/shadan_messages.csv | none | About 15 local + 6 tricky rows, nothing committed |
| 3 | SCRUM-12 | AY | Collect and label own local messages | data/private/ayan_messages.csv | none | Same as above |
| 4 | SCRUM-15 | AL | Collect and label own local messages | data/private/ali_messages.csv | none | Same as above |
| 5 | SCRUM-18 | AZ | Collect and label own local messages | data/private/azeem_messages.csv | none | Same as above |
| 6 | SCRUM-13 | AY | Load UCI, check duplicates, missing values and labels, write sources | spamdetect/data/load_uci.py, docs/data_sources.md | 1 | `load_uci()` returns shared format with `source=uci`; counts before and after cleaning printed; UCI cited |
| 7 | SCRUM-16 | AL | Write the anonymisation checklist | docs/anonymisation_checklist.md, data/README.md | none | Lists what to remove and how the manual review works |
| 8 | SCRUM-17 | AL | Write `anonymise()` and `anonymise_file()` | spamdetect/data/privacy.py, tests/test_privacy.py | 7 | Phones, links, emails, long IDs replaced; tests pass |
| 9 | SCRUM-26 | AL | Write the simple cleaner | spamdetect/text/simple_cleaner.py | none | Lowercase, no symbols or numbers, list of words |
| 10 | SCRUM-19 | AZ | Second manual review of all anonymised files, write tricky file | data/local/tricky_messages.csv | 2 to 5, 8 | Every message checked by someone other than its collector; disputed labels noted; tricky rows saved with `label=ham` |
| 11 | SCRUM-14 | AY | Merge reviewed local messages into one file | spamdetect/data/merge_local.py, data/local/local_messages.csv | 10 | At least 50 local rows, shared format, `load_local()` and `load_tricky()` work, no private data |
| 12 | SCRUM-20 | AZ | Write the split code | spamdetect/data/splits.py, data/splits/split_ids.json | 6, 11 | Dedup, 70/15/15 UCI split, 20 local holdout, IDs saved, same result every run |
| 13 | SCRUM-21 | AZ | Test the splits | tests/test_splits.py | 12 | No overlap between train and test, same seed gives same split, duplicates checked |
| 14 | SCRUM-27 | AL | Write the SMS-aware cleaner | spamdetect/text/sms_cleaner.py | 8 | Placeholders and OTP structure kept as in section 7.1 |
| 15 | SCRUM-28 | AL | Test both cleaners | tests/test_cleaners.py | 9, 14 | Links, OTPs, punctuation, empty text, Roman-Urdu words covered |
| 16 | SCRUM-24 | AY | Write BoW and TF-IDF code | spamdetect/text/vectorize.py | 9, 14 | `build_vectorizer` works for both kinds and both cleaners, fitted on train only |
| 17 | SCRUM-22 | SH | Scratch Naive Bayes: training | spamdetect/models/naive_bayes.py | 16 | `fit` computes priors and Laplace word chances |
| 18 | SCRUM-23 | SH | Scratch Naive Bayes: prediction | spamdetect/models/naive_bayes.py | 17 | `predict` and `predict_proba` work with log scores |
| 19 | SCRUM-29 | AL | Write the metrics code | spamdetect/evaluation/metrics.py, tests/test_metrics.py | none | All keys in section 9, divide-by-zero handled, tests pass |
| 20 | SCRUM-25 | AY | Write sklearn Naive Bayes and Logistic Regression | spamdetect/models/baselines.py | 16 | Both train on the same features and splits |
| 21 | SCRUM-30 | AZ | Test the scratch Naive Bayes | tests/test_naive_bayes.py | 18 | Hand-calculated small example matches; predictions and probabilities match sklearn on the same matrix; unseen word and empty message tested |

### Sprint 2: experiments, final model, demo (target 13 to 17 Dec)

| # | Key | Owner | Task | Files | Needs | Done when |
|---|---|---|---|---|---|---|
| 1 | SCRUM-31 | AZ | Write the imbalance code | spamdetect/models/imbalance.py | 16 | Oversampling and class weights work on training data only |
| 2 | SCRUM-36 | AY | Save and load the model bundle | spamdetect/models/model_io.py, tests/test_model_io.py | 16, 18, 20 | Saved then loaded model gives identical predictions |
| 3 | SCRUM-35 | AY | E3: compare the three models | experiments/e3_compare_models.py | 19, 20, 18 | Table saved with precision, recall, F1, macro F1, time |
| 4 | SCRUM-37 | AL | E5: Bag-of-Words vs TF-IDF | experiments/e5_bow_vs_tfidf.py | 19, 18 | Table with vocabulary size and F1 |
| 5 | SCRUM-39 | AZ | E4: imbalance methods | experiments/e4_imbalance.py | 1, 19 | Table and plots with false-positive trade-off |
| 6 | SCRUM-33 | SH | Freeze the final model | experiments/freeze_final_model.py | E3, E4, E5, 2 | Choice made on validation only, saved to `artifacts/final/` and `results/tables/final_model_choice.csv` |
| 7 | SCRUM-32 | SH | E1 and E2: UCI only vs UCI + local | experiments/e1_e2_uci_vs_local.py | 6 | Side-by-side table on the same 20 holdout messages, whole-number counts |
| 8 | SCRUM-34 | SH | Write the "which words pushed it" code | spamdetect/explain/token_evidence.py | 6 | `explain_message` returns words for spam and for ham, matching the model score |
| 9 | SCRUM-38 | AL | E6: most spammy words | experiments/e6_spammy_words.py | 6 | Table and bar chart |
| 10 | SCRUM-40 | AZ | E7: tricky messages | experiments/e7_tricky_messages.py | 6 | False positives out of total and short anonymised explanation of each |
| 11 | SCRUM-41 | AY | Build the Streamlit page | app/streamlit_app.py | 6 | Text box, Analyze button, result card; runs from a clean install |
| 12 | SCRUM-42 | SH | Add the "Why?" panel | app/why_panel.py | 8, 11 | Shows spam and ham words for the typed message |
| 13 | SCRUM-43 | AL | Add the comparison tab | app/compare_tab.py | 3, 4, 5 | Shows real saved results only |
| 14 | SCRUM-44 | AZ | Safety and About panels, input checks, samples | app/info_panels.py | 11 | Blank input rejected, long input rejected, samples without personal data |
| 15 | SCRUM-45 | SH | Set up the IEEE LaTeX report | report/main.tex, report/references.bib, report/sections/*.tex headings | none | Compiles in Overleaf, shared with all |
| 16 | SCRUM-49 | AY | Write Dataset and Methodology sections | report/sections/dataset.tex, methodology.tex | 6 | Describes data, splits, cleaning, features, models, imbalance |
| 17 | SCRUM-52 | AL | Write Abstract, Introduction, Related Work | report/sections/abstract.tex, introduction.tex, related_work.tex | 15 | Plain English, references added |

### Sprint 3: finish (target 18 to 19 Dec)

| # | Key | Owner | Task | Files | Needs | Done when |
|---|---|---|---|---|---|---|
| 1 | SCRUM-57 | AZ | Write Experiments and Results section | report/sections/results.tex | all experiments | Real tables and plots with a plain explanation |
| 2 | SCRUM-46 | SH | Write Ethics and Conclusion | report/sections/ethics.tex, conclusion.tex | none | Covers privacy, false positives, bias, misuse; global and Pakistani context |
| 3 | SCRUM-50 | AY | Write the final README | README.md | demo works | Install, run, tests, demo steps correct on a clean machine |
| 4 | SCRUM-51 | AY | Make the presentation slides | slides/ | results ready | Problem, data, method, results, demo, ethics |
| 5 | SCRUM-47 | SH | Member contributions and AI-use declaration | report/sections/contributions.tex, docs/ai_use_declaration.md | git history, PR notes | Based on real commits and the "AI help used" lines |
| 6 | SCRUM-53 | AL | Clean install test and final zip | none (test only) | 3 | Fresh environment runs tests and demo; zip made |
| 7 | SCRUM-54 | AL | Check no private data in Git | none (check only) | all | No raw messages, phones, names, links in repo or history |
| 8 | SCRUM-48, 55, 56, 58 | SH, AL, AY, AZ | Viva practice | none | all | Each member explains the whole project |

### Optional bonus (only if everything above is stable by 17 Dec, not in Jira)

- AL: Roman-Urdu analysis (`bonus/roman_urdu.py`)
- AY: DistilBERT on Colab or Kaggle GPU (`bonus/distilbert_model.py`, `bonus_distilbert.py`)
- AZ: add bonus results to the report
- SH: review

Cut order if late: DistilBERT, then Roman Urdu, then extras. Never cut: scratch Naive Bayes, local data, experiments, ethics, report.

### Each member's tasks in order

- SH: SCRUM-10, 11, 22, 23, 33, 32, 34, 42, 45, 46, 47, 48
- AY: SCRUM-12, 13, 14, 24, 25, 36, 35, 41, 49, 50, 51, 56
- AL: SCRUM-15, 16, 17, 26, 27, 28, 29, 37, 38, 43, 52, 53, 54, 55
- AZ: SCRUM-18, 19, 20, 21, 30, 31, 39, 40, 44, 57, 58

## 13. Tests

| File | Must check |
|---|---|
| test_privacy.py | Phones, links, emails, long IDs replaced; already clean text unchanged; empty text; mixed language |
| test_cleaners.py | Links, OTPs, punctuation, empty text, Roman-Urdu words; same result for training and demo |
| test_metrics.py | Known small example; divide by zero |
| test_splits.py | Same seed gives same split; no overlap between train and test; duplicates across splits; both classes present |
| test_naive_bayes.py | Hand-calculated example; unseen word; Laplace smoothing; probabilities sum to 1; empty message; matches sklearn on the same matrix |
| test_model_io.py | Saved and reloaded bundle predicts the same; explanation matches the score |

Run with `python -m pytest`.

## 14. Git workflow

- Never push to `main` directly.
- One branch per task: `ayan/scrum-24-vectorizer`, `ali/scrum-17-privacy`
- Start each task with `git pull origin main`
- Small commits, message starts with the Jira key: `SCRUM-24: add vectorizer`
- Each member commits from their own GitHub account (history is checked)
- Open a pull request to `main`. Shadan reviews and merges.
- Pull request text: what changed, test result, privacy check done, "AI help used".

## 15. Commands (from the repo root)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m pytest
python experiments/e3_compare_models.py
streamlit run app/streamlit_app.py
```

Colab or Kaggle is only for the DistilBERT bonus or for a teammate without a good laptop. Never upload `data/private/` there. Do not commit notebook outputs.

## 16. Main risks

| Risk | What to do |
|---|---|
| Too few local messages or too few spam/ham of one kind | Collect early, keep 20 holdout, state the limits |
| Private data reaches Git or screenshots | Ignore private folder, manual sign-off, final check (SCRUM-54) |
| Data leakage or repeated tuning on the holdout | Fit on train only, freeze before final tests |
| Small holdout looks better than it is | Show whole-number counts, avoid big claims |
| Real alerts marked as spam | Tricky test, safety note, no auto-block |
| Scratch Naive Bayes is wrong but scores well | Hand example and sklearn match test |
| Last-day integration problems | Merge to `main` often, finish features by 19 Dec |

## 17. Viva: what each member must be able to explain

- The whole pipeline from raw message to prediction
- How Naive Bayes works and why we add 1 (Laplace)
- Why we compare with sklearn and what the test shows
- Why precision and recall matter more than accuracy here
- Why a good message marked as spam is a costly mistake
- Why train, validation, test and local holdout are separate
- What privacy steps we took
- How the "Why?" panel gets its words
- Their own files, plus a basic idea of everyone else's
