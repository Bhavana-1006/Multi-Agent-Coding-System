import os
from functools import lru_cache
from typing import Any, Dict, Optional

import yaml

_DEFAULT_CONFIG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
)


@lru_cache(maxsize=1)
def load_config(config_path: str = _DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load centralized YAML configuration from disk, returning {} if absent."""
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def get_section(section: str, config_path: Optional[str] = None) -> Dict[str, Any]:
    """Return a top-level configuration section as a dict."""
    cfg = load_config(config_path) if config_path else load_config()
    val = cfg.get(section, {})
    return val if isinstance(val, dict) else {}
