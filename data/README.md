# Data Directory

- `raw/uci/`: Downloaded UCI SMS Spam Collection (ignored by Git).
- `private/`: Raw collected messages before anonymisation (never committed to Git).
- `local/`: Anonymised local messages (`local_messages.csv`) and tricky test messages (`tricky_messages.csv`).
- `processed/`: Generated cleaned data (ignored by Git).
- `splits/`: Saved split IDs (`split_ids.json`).

All CSV files use columns: `id,text,label,source,language`.
