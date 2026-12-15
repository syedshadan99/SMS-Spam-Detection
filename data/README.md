# Data Directory

- `raw/uci/`: Official UCI download cache; ignored by Git.
- `private/`: Human-owned collection, synthetic-run, and review inputs; ignored and never opened by the coding agent.
- `local/local_messages.csv`: Approved shared rows from `local`, `synthetic`, and `synthetic_test` sources.
- `local/tricky_messages.csv`: Separate ham-only `tricky` challenge rows.
- `processed/`: Regenerable UCI clean data; ignored by Git.
- `splits/split_ids.json`: Deterministic split identities; regenerated only from approved source files.

Shared files use `id,text,label,source,language`. Private preparation inputs may use different schemas described in `MASTER_ARCHITECTURE.md`. Synthetic text is not phone-collected data; real web text is eligible only after exact-source verification and independent review. Do not merge or publish data while provenance, privacy review, source categories, or the instructor's synthetic-data policy remain unresolved.
