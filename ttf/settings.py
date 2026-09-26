"""User preferences of the desktop application (for example, 'do not show the welcome window again').

Preferences are stored in a small JSON file in the user profile:
%APPDATA%\\TTF\\settings.json on Windows and ~/.config/ttf/settings.json elsewhere.
Only interface preferences are stored; never analysis data.
"""

from __future__ import annotations

import json
import os
from typing import Any

DEFAULTS = {"show_welcome": True, "language": "es"}


def settings_path() -> str:
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return os.path.join(base, "TTF", "settings.json")
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "ttf", "settings.json")


def load() -> dict[str, Any]:
    try:
        with open(settings_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return {**DEFAULTS, **(data if isinstance(data, dict) else {})}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save(**values: Any) -> None:
    data = load()
    data.update(values)
    path = settings_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
    except OSError:
        pass  # preferences are a convenience; failing to save them must never stop the application


def show_welcome() -> bool:
    return bool(load().get("show_welcome", True))


def language() -> str:
    """Interface language ('es' or 'en')."""
    lang = load().get("language", "es")
    return lang if lang in ("es", "en") else "es"
