"""Application configuration.

Loads settings from two YAML files and environment variables:

- `configs/model.yaml` — model versions, feature lists, hyperparameters.
- `configs/thresholds.yaml` — APPROVE / REVIEW / BLOCK decision thresholds.
- Environment variables — secrets (DB passwords, API keys) and runtime overrides.

Secrets must come from environment variables and are never committed to source
control. The `.env` file is gitignored for this reason.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover - optional in minimal installs
    load_dotenv = None  # type: ignore

BASE_DIR = Path(__file__).resolve().parents[2]  # repo root
CONFIG_DIR = BASE_DIR / "configs"


@dataclass
class AppConfig:
    """Holds all configuration loaded from YAML + environment.

    Attributes
    ----------
    model:
        Parsed contents of `configs/model.yaml`.
    thresholds:
        Parsed contents of `configs/thresholds.yaml`.
    """

    model: dict[str, Any]
    thresholds: dict[str, Any]

    # --- Convenience properties for values used across the app ---

    @property
    def model_version(self) -> str:
        return str(self.model.get("version", "v1"))

    @property
    def feature_schema_version(self) -> str:
        return str(self.model.get("feature_schema_version", "v1"))

    @property
    def target_column(self) -> str:
        return str(self.model.get("target_column", "isFraud"))

    @property
    def time_column(self) -> str:
        return str(self.model.get("time_column", "TransactionDT"))

    @property
    def id_columns(self) -> list[str]:
        return [str(c) for c in self.model.get("id_columns", ["TransactionID"])]

    @property
    def categorical_columns(self) -> list[str]:
        return [str(c) for c in self.model.get("categorical_columns", [])]

    @property
    def drop_columns(self) -> list[str]:
        return [str(c) for c in self.model.get("drop_columns", [])]

    @property
    def block_probability(self) -> float:
        return float(self.thresholds.get("decision", {}).get("block_probability", 0.8))

    @property
    def review_probability(self) -> float:
        return float(self.thresholds.get("decision", {}).get("review_probability", 0.4))

    @property
    def operating_threshold(self) -> float:
        return float(self.thresholds.get("decision", {}).get("operating_threshold", 0.4))


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at top level")
    return data


def load_config(config_dir: str | Path | None = None, env_prefix: str = "") -> AppConfig:
    """Load model.yaml and thresholds.yaml into an AppConfig object.

    Env var overlay (optional): <PREFIX>MODEL__<KEY> etc. Kept minimal so secrets
    still arrive through dedicated environment variables consumed by the storage
    and events modules.

    Parameters
    ----------
    config_dir:
        Directory containing model.yaml and thresholds.yaml. Defaults to the
        `configs/` folder at the repo root.
    env_prefix:
        Unused in this version; reserved for future env-var overlays.
    """
    if load_dotenv:
        # Load .env if present; do not fail if missing.
        load_dotenv(override=False)

    config_dir = Path(config_dir or CONFIG_DIR)
    # YAML files are wrapped under a top-level key ("model", "decision");
    # unwrap so AppConfig.model / AppConfig.thresholds hold the inner mapping.
    raw_model = _load_yaml(config_dir / "model.yaml")
    model_cfg = raw_model.get("model", raw_model) if isinstance(raw_model, dict) else raw_model
    raw_thresholds = _load_yaml(config_dir / "thresholds.yaml")
    thresholds_cfg = (
        raw_thresholds.get("decision", raw_thresholds) if isinstance(raw_thresholds, dict) else raw_thresholds
    )
    return AppConfig(model=model_cfg, thresholds=thresholds_cfg)


def get_env(name: str, default: str | None = None) -> str | None:
    """Read an environment variable, returning `default` if it is not set."""
    return os.environ.get(name, default)


def require_env(name: str) -> str:
    """Read a required environment variable or raise a clear error if missing."""
    value = os.environ.get(name)
    if value is None or value == "":
        raise RuntimeError(f"Required environment variable {name!r} is not set")
    return value