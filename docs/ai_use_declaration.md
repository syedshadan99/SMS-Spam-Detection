# AI Use Declaration

Group 12 AI use declaration for CS-344L Artificial Intelligence Lab (Air University Islamabad, Fall 2026), based on merged pull requests and member declarations.

| Member | Branch / Merged PRs | AI Help Used | What AI Was Used For | Human Verification |
|---|---|---|---|---|
| Shadan (Lead) | `shadan` (PR #1, #3, #4) | Yes | Drafting `MASTER_ARCHITECTURE.md` scaffold; implementing `results_io.py`, `naive_bayes.py`, `token_evidence.py`, `why_panel.py`, `freeze_final_model.py`, `e1_e2_uci_vs_local.py`, `references.bib`, `ethics.tex`, `conclusion.tex`, `contributions.tex`; formatting/anonymising local SMS rows in `data/private/shadan_messages.csv`; and implementing shared dependency modules (`load_uci.py`, `vectorize.py`, `baselines.py`, `model_io.py`, `splits.py`, `imbalance.py`, and unit tests) in PR #4. | Reviewed all generated code, verified `pytest` (24/24 passing) and real UCI dataset loading (`load_uci()`), and validated `MultinomialNaiveBayes` parity against Scikit-learn. |
| Ali Imran | `ali` (PR #2) | Pending PR note | Implemented `privacy.py`, `simple_cleaner.py`, `sms_cleaner.py`, `metrics.py`, unit tests (`test_privacy.py`, `test_cleaners.py`, `test_metrics.py`), and `abstract.tex`, `introduction.tex`, `related_work.tex`. | All 16 tests in Ali's PR #2 pass in `pytest`. Update AI-use line after collecting Ali's confirmation. |
| Ayan | `ayan` (pending) | Pending PR note | Assigned `merge_local.py`, `e3_compare_models.py`, `streamlit_app.py`, `dataset.tex`, `methodology.tex`, `README.md`, and `slides/`. | Update after Ayan's PRs are merged. |
| Azeem | `azeem` (pending) | Pending PR note | Assigned local/tricky manual review (`tricky_messages.csv`), `e4_imbalance.py`, `e7_tricky_messages.py`, `info_panels.py`, and `results.tex`. | Update after Azeem's PRs are merged. |

Every team member remains responsible for understanding and defending the full pipeline, mathematical derivations, dataset splits, and evaluation metrics in the individual viva.
