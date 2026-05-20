"""YAML-backed configuration manager with dotted-key lookup."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigManager:
    """Load and query YAML configuration values."""

    def __init__(self, config_path: Path | str):
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        self._data = loaded if isinstance(loaded, dict) else {}

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value by dotted path, with optional default."""
        if not key:
            return default

        cursor: Any = self._data
        for token in key.split("."):
            if not isinstance(cursor, dict) or token not in cursor:
                return default
            cursor = cursor[token]
        return cursor

    @property
    def data(self) -> dict[str, Any]:
        """Return the full raw config dictionary."""
        return self._data

