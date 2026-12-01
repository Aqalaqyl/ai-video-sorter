"""Where Video Sorter keeps its settings and the frame cache."""

from __future__ import annotations

import os
from pathlib import Path


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    path = Path(base) / "video-sorter"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
    path = Path(base) / "video-sorter"
    path.mkdir(parents=True, exist_ok=True)
    return path / "settings.json"


def embedding_db_path() -> Path:
    return cache_dir() / "embeddings.sqlite"


def model_cache_dir() -> Path:
    path = cache_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path
