# Data sources and preparation

## UCI SMS Spam Collection

- Name: SMS Spam Collection, UCI Machine Learning Repository, dataset 228.
- Official page: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
- DOI: <https://doi.org/10.24432/C5CC84>
- Authors: Tiago Almeida and Jos Hidalgo.
- Citation: Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84.
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- UCI-reported size: 5,574 instances.
- Raw cache: `data/raw/uci/SMSSpamCollection` (ignored by Git).
- Clean generated data: `data/processed/uci_clean.csv` (ignored by Git).

The source is a headerless text file with one `label<TAB>message` record per line. The parser splits only at the first tab, decodes UTF-8 with the architecture-approved Latin-1 fallback, and counts malformed and invalid records without printing message contents. Labels are normalized to lowercase `ham` or `spam`; empty messages are excluded. Stored text is Unicode NFC with outer and repeated whitespace normalized while retaining case, punctuation, numbers, and wording. Same-label duplicate identities retain the first source occurrence. Conflicting-label identity groups are excluded rather than guessed.

The shared schema is `id,text,label,source,language`. UCI rows use `source=uci` and the corpus-level tag `language=en`; this is not per-message language detection. `normalise_text()` applies NFC, lowercase, trimming, and whitespace collapse. `make_id()` takes the first 12 hexadecimal characters of SHA-1 over that normalized text encoded as UTF-8. The ID is deterministic, is not anonymisation, and is not derived from the label.

On 2026-12-15, the cached official-format file yielded 5,574 observed nonblank records; 5,574 parsed; no malformed rows, missing labels, missing text, or invalid labels; 415 duplicate records removed; no conflicting-label groups; and 5,159 retained records (4,517 ham, 642 spam). These are measurements from this local run, not constants used by the loader. The processed file was regenerated under the SHA-1 convention and remains ignored/untracked.

## Pakistani and synthetic sources

The V2 source categories are `local`, `synthetic`, `synthetic_test`, and `tricky`, in addition to `uci`. `local` is reserved for exact real public-web message quotations whose source was verified by a human; it is holdout-only. `synthetic` is Run A training data, `synthetic_test` is independently generated Run B holdout data, and `tricky` is independently generated Run C ham-only challenge data. Synthetic samples are AI-assisted and are not messages collected from Pakistani phones. Pattern-reference URLs do not prove that synthetic wording appeared verbatim on those pages.

The current repository's tracked local CSVs were last found to use contributor names in `source`, which violates the V2 source vocabulary. Their provenance and review eligibility were not established by that audit. Do not use them for V2 splitting, evaluation, or publication until the approved human handoff has been prepared and the shared outputs rebuilt. The combined synthetic input described by the project owner is not equivalent to separate Run A/B/C generation; no run files or reviewed handoff were available at the time of validation. Do not infer Run B from Run A or present synthetic evaluation as real-world performance.

Private collections and review handoffs belong only in ignored `data/private/`. Human collectors remove identifiers, and an independent human reviewer checks labels and remaining identifying details. Automated patterns cannot reliably find names or contextual identifiers. Shared CSVs may be committed only after the human review and publication approval required by the project workflow. Raw UCI and processed UCI files remain local and ignored.

## Limitations

The UCI corpus is predominantly English and does not adequately represent Pakistani SMS patterns or Roman Urdu. The local holdout is expected to be small. Results must state the provenance of each source and must not claim verified performance on Pakistani messages when only UCI or synthetic data was evaluated.
