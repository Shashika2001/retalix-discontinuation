"""
settings.py - Deployment settings from config.yaml, overridable by environment variables.

Training settings stay in src/config.py; this module only covers serving,
batch scoring, the evaluation gate and monitoring.

    from src.settings import settings
    settings["serving"]["port"]
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

from . import config

CONFIG_FILE = Path(os.environ.get("RETALIX_CONFIG", config.PROJECT_ROOT / "config.yaml"))

# environment variable -> (section, key, type)
ENV_OVERRIDES = {
    "SERVE_HOST": ("serving", "host", str),
    "SERVE_PORT": ("serving", "port", int),
    "REQUEST_LOG_DB": ("serving", "request_log_db", str),
    "BATCH_OUTPUT_DIR": ("batch", "output_dir", str),
    "BATCH_RUN_LOG": ("batch", "run_log", str),
    "GATE_MIN_SLICE_F1": ("gate", "min_slice_f1", float),
    "GATE_MAX_SLICE_F1_DROP": ("gate", "max_slice_f1_drop", float),
}


def load_settings(path: Path = CONFIG_FILE) -> dict:
    s = yaml.safe_load(Path(path).read_text())
    for env, (section, key, cast) in ENV_OVERRIDES.items():
        if os.environ.get(env):
            s[section][key] = cast(os.environ[env])
    return s


def project_path(p: str | Path) -> Path:
    """Relative paths in config.yaml are relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


settings = load_settings()


def fresh() -> dict:
    """A copy re-read from disk and environment (used by tests)."""
    return copy.deepcopy(load_settings())
