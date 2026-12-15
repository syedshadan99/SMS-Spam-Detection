import json
from pathlib import Path

from spamdetect.config import FINAL_CONFIG_PATH, FIGURES_DIR, TABLES_DIR


def save_table(df, name: str) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    filename = name if name.endswith(".csv") else f"{name}.csv"
    out_path = TABLES_DIR / filename
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def save_figure(fig, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    filename = name if Path(name).suffix else f"{name}.png"
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    return out_path


def metrics_row(experiment, split, cleaner, features, model, params, imbalance, metrics, seconds) -> dict:
    return {
        "experiment": experiment,
        "split": split,
        "cleaner": cleaner,
        "features": features,
        "model": model,
        "params": json.dumps(params or {}, sort_keys=True, separators=(",", ":")),
        "imbalance": imbalance,
        "n_ham": metrics["n_ham"],
        "n_spam": metrics["n_spam"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "macro_f1": metrics["macro_f1"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "seconds": float(seconds),
    }


def save_final_config(cfg: dict) -> Path:
    FINAL_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = FINAL_CONFIG_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(FINAL_CONFIG_PATH)
    return FINAL_CONFIG_PATH


def load_final_config() -> dict:
    if not FINAL_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Final model configuration not found: {FINAL_CONFIG_PATH}")
    return json.loads(FINAL_CONFIG_PATH.read_text(encoding="utf-8"))
