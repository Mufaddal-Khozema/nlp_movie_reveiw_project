"""Shared config + path helpers.

Reads ``config/discovery.yaml`` and ``config/selectors.yaml`` and raises
clear, actionable errors when a file is missing or malformed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
WEB_DIR = ROOT / "web"
EXPORTS_DIR = DATA_DIR / "exports"
RAW_DIR = DATA_DIR / "raw"
LABELED_DIR = DATA_DIR / "labeled"


def db_path() -> Path:
    """SQLite path (``REVIEWS_DB`` overrides the default)."""
    override = os.environ.get("REVIEWS_DB")
    return Path(override) if override else DATA_DIR / "reviews.db"


def _load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. "
            f"Create config/{name} (see docs/PLAN.md for the expected keys)."
        )
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ValueError(f"Could not parse {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level.")
    return data


def load_discovery() -> dict[str, Any]:
    """Return the discovery config (listing URLs + optional exclusions)."""
    data = _load_yaml("discovery.yaml")
    data.setdefault("imdb_list_url", "")
    data.setdefault("letterboxd_list_url", "")
    data.setdefault("exclude_imdb_ids", [])
    for key in ("imdb_list_url", "letterboxd_list_url"):
        if data[key] is None:
            data[key] = ""
        data[key] = str(data[key]).strip()
    if not isinstance(data["exclude_imdb_ids"], list):
        raise ValueError("config/discovery.yaml: exclude_imdb_ids must be a list.")
    return data


def load_selectors() -> dict[str, Any]:
    """Return the selector config, validating the two platform blocks."""
    data = _load_yaml("selectors.yaml")
    for platform in ("imdb", "letterboxd"):
        if platform not in data or not isinstance(data[platform], dict):
            raise ValueError(
                f"config/selectors.yaml is missing the '{platform}' block."
            )
        for section in ("listing", "reviews"):
            if section not in data[platform]:
                raise ValueError(
                    f"config/selectors.yaml is missing '{platform}.{section}'."
                )
    return data
