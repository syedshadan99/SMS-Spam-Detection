# Anonymisation and review checklist

Use the project's `anonymise_file()` function locally on authorized inputs. It preserves CSV columns and rewrites only the `text` field. Automated patterns are an initial aid and cannot reliably recognize personal names, contextual identifiers, real OTPs, or every account reference.

## Collector check

- [ ] Replace Pakistani and international phone numbers with `<PHONE>`.
- [ ] Replace HTTP(S), WWW, bare-domain, and shortened links with `<URL>`.
- [ ] Replace email addresses with `<EMAIL>`.
- [ ] Replace CNICs, IBANs, account references, long identifiers, and tracking IDs with `<ID>`.
- [ ] Replace personal names and other contextual identifiers manually with `<NAME>` or an approved redaction.
- [ ] Remove real OTPs, credentials, addresses, and sensitive payment details manually. Short public service codes of six digits or fewer may be useful pattern evidence, but never keep a real authentication code.
- [ ] Preserve harmless wording and approved placeholders; do not rewrite a genuine message to improve model behavior.
- [ ] Confirm that the assigned label and language category reflect the actual message context.
- [ ] Keep raw and anonymised intermediate files under ignored `data/private/`.

## Independent reviewer check

- [ ] A reviewer other than the collector checks every candidate row and confirms provenance and label context.
- [ ] Inspect the anonymised wording for names, numbers, URLs, email addresses, account details, OTPs, and indirect identifiers that regular expressions may miss.
- [ ] Resolve disputed labels or language tags with the collector; do not silently pick a label.
- [ ] For `source=local`, verify the exact public-page wording and record its source evidence in the private reviewed-source handoff. A pattern-reference URL for synthetic data is not an exact-quote source.
- [ ] Record review and publication approval through the team's approved process. Do not infer review from a successful automated check or a Jira status alone.

## Shared-output gate

- [ ] Only reviewed, approved rows enter the shared `data/local/` files.
- [ ] Shared columns are exactly `id,text,label,source,language`; contributor identity is never used as a source value.
- [ ] `source=synthetic`, `synthetic_test`, and `tricky` remain separated by their training/evaluation roles.
- [ ] `tricky` contains ham only and remains out of all normal splits.
- [ ] Check `git status` and `git diff` without printing message bodies. Never stage anything in `data/private/`.
