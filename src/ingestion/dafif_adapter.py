from __future__ import annotations

from pathlib import Path
import pandas as pd


def discover_tabular_files(root: str = "data/raw/dafif") -> list[Path]:
    """Find locally downloaded DaFiF tabular files without assuming a schema."""
    root_path = Path(root)
    if not root_path.exists():
        return []
    return sorted([*root_path.rglob("*.csv"), *root_path.rglob("*.xlsx")])


def read_tabular_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")
