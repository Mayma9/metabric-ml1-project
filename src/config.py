"""Load the project configuration from configs/config.yaml.

Every module reads its paths and settings from here, so nothing is hard-coded.

Usage:
    from src.config import load_config, get_path
    cfg = load_config()
    seed = cfg["project"]["seed"]
    raw_csv = get_path("raw_data")

Command line (prints a short summary):
    python -m src.config
"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
REQUIRED_SECTIONS = ("project", "paths", "data", "features", "split", "cv", "scoring", "models", "mlflow")


@lru_cache(maxsize=None)
def _read_yaml(path: Path) -> dict[str, Any]:
    """Read and check the YAML file once; later calls reuse the result."""
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    missing = [s for s in REQUIRED_SECTIONS if s not in config]
    if missing:
        raise KeyError(f"{path} is missing the section(s): {', '.join(missing)}")
    return config


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Return a copy of the configuration, so a caller cannot change it for everyone else."""
    return copy.deepcopy(_read_yaml(Path(path).resolve()))


def get_path(key: str, config: dict[str, Any] | None = None) -> Path:
    """Absolute path of an entry of the `paths` section, resolved from the project root."""
    config = config if config is not None else load_config()
    return PROJECT_ROOT / config["paths"][key]


if __name__ == "__main__":
    cfg = load_config()
    print(f"Project: {cfg['project']['name']} | seed = {cfg['project']['seed']}")
    for name in cfg["paths"]:
        print(f"  {name:<15} {get_path(name, cfg)}")
    print(f"Models configured: {', '.join(cfg['models'])}")
