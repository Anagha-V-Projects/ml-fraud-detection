"""Application configuration from YAML files and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = BASE_DIR / "configs"


@dataclass
class AppConfig:
    model: dict[str, Any]
    thresholds: dict[str, Any]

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
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at top level")
    return data


def load_config(config_dir: str | Path | None = None, env_prefix: str = "") -> AppConfig:
    if load_dotenv:
        load_dotenv(override=False)

    config_dir = Path(config_dir or CONFIG_DIR)
    raw_model = _load_yaml(config_dir / "model.yaml")
    model_cfg = raw_model.get("model", raw_model) if isinstance(raw_model, dict) else raw_model
    raw_thresholds = _load_yaml(config_dir / "thresholds.yaml")
    thresholds_cfg = (
        raw_thresholds.get("decision", raw_thresholds) if isinstance(raw_thresholds, dict) else raw_thresholds
    )
    return AppConfig(model=model_cfg, thresholds=thresholds_cfg)


def get_env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if value is None or value == "":
        raise RuntimeError(f"Required environment variable {name!r} is not set")
    return value
