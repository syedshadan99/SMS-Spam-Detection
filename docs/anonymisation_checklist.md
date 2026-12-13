# Anonymisation Checklist

## What to remove or mask
- [ ] Replace phone numbers with `<PHONE>` (via `anonymise()` in `spamdetect/data/privacy.py`)
- [ ] Replace links and URLs with `<URL>`
- [ ] Replace email addresses with `<EMAIL>`
- [ ] Replace long ID-like digit strings (account numbers, IBANs, CNICs) with `<ID>`
- [ ] Remove personal names, usernames, and any location/branch details that identify a person by hand
- [ ] Verify no raw files remain outside `data/private/` (only `data/private/.gitkeep` is tracked in Git)

## How the manual review works
1. **Collector pass (`SCRUM-11, 12, 15, 18`)**: Each member collects their raw messages in `data/private/<name>_messages.csv` (`text,label,kind,language`) and runs `anonymise_file()` to generate an anonymised copy.
2. **Manual name check**: Because automated regexes cannot reliably detect all personal names or sensitive context, the collector manually inspects every message and removes any remaining names or identifying details.
3. **Second-member review (`SCRUM-19`)**: A second team member (different from the collector) reads every anonymised message by hand to confirm no phone numbers, names, links, emails, or account IDs remain, and signs off in the pull request.
4. **Label disagreements**: If the reviewer disagrees with a message's `spam`/`ham` label, the disagreement is noted in the PR rather than silently changed.
5. **Merge into shared local files (`SCRUM-14`)**: Only after second-member sign-off are the anonymised rows added to `data/local/local_messages.csv` and `data/local/tricky_messages.csv` in the shared `id,text,label,source,language` format.
