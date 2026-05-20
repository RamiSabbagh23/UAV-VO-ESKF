"""Filesystem and serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


def ensure_dir(path: Path | str) -> Path:
    """Create directory if missing and return its Path."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_image(image: np.ndarray, output_path: Path | str) -> None:
    """Save RGB or grayscale image to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(image)
    if arr.ndim == 2:
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
    elif arr.ndim == 3 and arr.shape[2] in (1, 3):
        if arr.shape[2] == 1:
            img = Image.fromarray(arr[:, :, 0].astype(np.uint8), mode="L")
        else:
            img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    else:
        raise ValueError(f"Unsupported image shape for save_image: {arr.shape}")
    img.save(out)


def save_metadata(data: dict[str, Any], output_path: Path | str) -> None:
    """Save dictionary as formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def save_dataframe(df: pd.DataFrame, output_path: Path | str, format: str = "csv") -> None:
    """Save DataFrame to disk (CSV or parquet)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = str(format).lower()
    if fmt == "csv":
        df.to_csv(out, index=False)
    elif fmt == "parquet":
        df.to_parquet(out, index=False)
    else:
        raise ValueError(f"Unsupported dataframe format: {format}")

