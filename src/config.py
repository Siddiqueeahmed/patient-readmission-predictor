"""Central config loader — reads config.yaml and exposes a typed dict."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"
_cached: dict[str, Any] | None = None


def load_config(path: Path = _CONFIG_PATH) -> dict[str, Any]:
    global _cached
    if _cached is None:
        with open(path) as f:
            _cached = yaml.safe_load(f)
    return _cached


def get(key_path: str, default: Any = None) -> Any:
    """Dot-separated key access, e.g. get('model.random_state')."""
    cfg = load_config()
    parts = key_path.split(".")
    val: Any = cfg
    for part in parts:
        if not isinstance(val, dict):
            return default
        val = val.get(part, default)
    return val
