# Data Sources

## 1. UCI SMS Spam Collection
- **Source:** UCI Machine Learning Repository (Dataset ID: 228), downloaded automatically to `data/raw/uci/` by `spamdetect/data/load_uci.py`.
- **Size:** 5,574 raw English SMS messages (ham and spam).
- **Citation:** Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. Proceedings of the 11th ACM Symposium on Document Engineering (DocEng), pp. 259–262.

## 2. Local Pakistani SMS Messages
- **File:** `data/local/local_messages.csv`
- **Contents:** Anonymised and manually reviewed English, Roman-Urdu, and mixed-language messages collected by the team (`source=local`).

## 3. Tricky Legitimate Messages
- **File:** `data/local/tricky_messages.csv`
- **Contents:** Anonymised real-style normal messages (`label=ham`, `source=tricky`) such as bank alerts, OTPs, and delivery notifications used only for false-positive evaluation.
