import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from spamdetect.config import LABEL_TO_INT, RANDOM_SEED, THRESHOLD
from spamdetect.evaluation.metrics import compute_metrics

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_EPOCHS = 3
DEFAULT_MAX_LENGTH = 128
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 2e-5


class _SmsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None, tokenizer, max_length: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self) -> int:
        return self.encodings["input_ids"].size(0)

    def __getitem__(self, idx: int) -> dict:
        item = {key: val[idx] for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def _get_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _extract_texts_and_labels(df) -> tuple[list[str], list[int]]:
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("DataFrame must contain text and label columns.")
    if df.empty or df["text"].isna().any() or df["label"].isna().any():
        raise ValueError("DataFrame must be non-empty and have no missing text or labels.")
    labels = df["label"].astype(str).str.strip().str.lower()
    if not labels.isin(LABEL_TO_INT).all():
        raise ValueError("Labels must be ham or spam.")
    return df["text"].astype(str).tolist(), labels.map(LABEL_TO_INT).astype(int).tolist()


def train_distilbert(
    train_df,
    val_df=None,
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = DEFAULT_EPOCHS,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LR,
    seed: int = RANDOM_SEED,
    device: str | None = None,
) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be >= 1.")
    if not (64 <= max_length <= 128):
        raise ValueError("max_length must be between 64 and 128.")

    _set_all_seeds(seed)
    target_device = _get_device(device)
    train_texts, train_labels = _extract_texts_and_labels(train_df)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(target_device)

    train_dataset = _SmsDataset(train_texts, train_labels, tokenizer, max_length)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    best_val_f1 = -1.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(target_device)
            attention_mask = batch["attention_mask"].to(target_device)
            labels = batch["labels"].to(target_device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(len(train_loader), 1)
        if val_df is not None and not val_df.empty:
            bundle = {"model": model, "tokenizer": tokenizer, "max_length": max_length}
            val_metrics = evaluate_distilbert(bundle, val_df)
            val_f1 = val_metrics["f1"]
            print(f"Epoch {epoch + 1}/{epochs} - train_loss: {avg_loss:.4f} - val_f1: {val_f1:.4f}")
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"Epoch {epoch + 1}/{epochs} - train_loss: {avg_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(target_device)

    model.eval()
    return {
        "model": model,
        "tokenizer": tokenizer,
        "max_length": max_length,
        "seed": seed,
        "epochs": epochs,
        "model_name": model_name,
    }


def predict_distilbert(model, texts, batch_size: int = 32) -> np.ndarray:
    text_list = [str(t) for t in texts]
    if not text_list:
        return np.asarray([], dtype=float)

    hf_model = model["model"]
    tokenizer = model["tokenizer"]
    max_length = int(model.get("max_length", DEFAULT_MAX_LENGTH))
    device = next(hf_model.parameters()).device

    hf_model.eval()
    dataset = _SmsDataset(text_list, None, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    probs = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = hf_model(input_ids=input_ids, attention_mask=attention_mask).logits
            batch_probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            probs.append(batch_probs)

    return np.concatenate(probs).astype(float)


def evaluate_distilbert(model, eval_df, threshold: float = THRESHOLD) -> dict:
    texts, y_true = _extract_texts_and_labels(eval_df)
    probs = predict_distilbert(model, texts)
    preds = (probs >= threshold).astype(int)
    return compute_metrics(y_true, preds)


def save_distilbert(model_bundle: dict, output_dir: str | Path) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    hf_model = model_bundle["model"]
    tokenizer = model_bundle["tokenizer"]
    hf_model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    config = {
        "max_length": int(model_bundle.get("max_length", DEFAULT_MAX_LENGTH)),
        "seed": int(model_bundle.get("seed", RANDOM_SEED)),
        "epochs": int(model_bundle.get("epochs", DEFAULT_EPOCHS)),
        "model_name": str(model_bundle.get("model_name", DEFAULT_MODEL_NAME)),
        "threshold": THRESHOLD,
    }
    (out_path / "distilbert_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_distilbert(model_dir: str | Path, device: str | None = None) -> dict:
    in_path = Path(model_dir)
    if not in_path.exists():
        raise FileNotFoundError(f"DistilBERT model directory not found: {in_path}")
    target_device = _get_device(device)
    tokenizer = AutoTokenizer.from_pretrained(in_path)
    hf_model = AutoModelForSequenceClassification.from_pretrained(in_path)
    hf_model.to(target_device)
    hf_model.eval()
    config_path = in_path / "distilbert_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    return {
        "model": hf_model,
        "tokenizer": tokenizer,
        "max_length": int(config.get("max_length", DEFAULT_MAX_LENGTH)),
        "seed": int(config.get("seed", RANDOM_SEED)),
        "epochs": int(config.get("epochs", DEFAULT_EPOCHS)),
        "model_name": str(config.get("model_name", DEFAULT_MODEL_NAME)),
    }
