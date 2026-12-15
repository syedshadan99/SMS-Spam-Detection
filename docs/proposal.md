# Project proposal

## Problem

SMS spam and scam messages can cause financial loss and can be difficult to distinguish from legitimate bank, verification, courier, and service alerts. The project builds a local educational classifier that labels one entered message as spam or ham and explains the words that influenced the model. It does not connect to a phone or block messages.

## Context and data

The primary benchmark is the UCI SMS Spam Collection, cited in `docs/data_sources.md`. Pakistani-context evaluation is planned through exact real message quotations verified against public pages and separately generated AI-assisted synthetic runs. Synthetic messages are not phone-collected data. Their use toward the instructor's local-data requirement requires instructor clarification. Each source keeps its own training or evaluation role, and private inputs remain local until anonymised, independently reviewed, and approved for sharing.

## Method

The planned pipeline validates source data, assigns deterministic SHA-1 text IDs, creates source-based partitions, compares simple and SMS-aware token cleaners with bag-of-words and TF-IDF, and evaluates scratch Multinomial Naive Bayes, Scikit-learn MultinomialNB, and Logistic Regression. Model selection uses UCI validation data; the frozen model is evaluated on held-out data. A local Streamlit app provides a prediction and token-level evidence without storing entered text.

## Work sequence and responsibilities

The team plan follows `MASTER_ARCHITECTURE.md`: repository and UCI foundations; privacy and data review; source-based integration and splits; text and model implementation; validation experiments and human-confirmed model freeze; final evaluation, explainability, app, report, and presentation. File ownership follows the architecture. Human-only work includes exact-source confirmation, data rewrites, independent manual review, instructor policy clarification, and contribution confirmation.

## Current limitations

The available UCI cache is predominantly English. Current tracked local files use legacy contributor-name source tags and cannot be used under the updated source categories. The combined synthetic input has not been inspected by the coding agent and does not establish independent Run A, B, and C generation. Local evaluation and final-model claims remain pending reviewed, eligible inputs.
