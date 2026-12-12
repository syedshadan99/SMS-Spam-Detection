from pathlib import Path
from spamdetect.config import RESULTS_DIR


def save_table(df, name: str) -> Path:
    tables_dir = RESULTS_DIR / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    filename = name if name.endswith(".csv") else f"{name}.csv"
    out_path = tables_dir / filename
    df.to_csv(out_path, index=False)
    return out_path


def save_figure(fig, name: str) -> Path:
    figures_dir = RESULTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    filename = name if Path(name).suffix else f"{name}.png"
    out_path = figures_dir / filename
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    return out_path
