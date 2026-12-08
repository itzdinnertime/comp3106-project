"""Project root and the settings from config/config.yaml, shared by every module."""

from pathlib import Path

import yaml

# src/config.py is one level below the project root.
ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
