"""Configuration loader and path resolution utilities."""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        config: Dict[str, Any] = yaml.safe_load(fh)

    config["_project_root"] = str(PROJECT_ROOT)
    return config


def resolve_path(relative_or_abs: str, root: Optional[Path] = None) -> Path:
    """Resolve a path relative to project root unless already absolute."""
    base = root if root else PROJECT_ROOT
    candidate = Path(relative_or_abs)
    return candidate if candidate.is_absolute() else (base / candidate)
