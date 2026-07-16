from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.common.config_schema import RootConfig, parse_config
from src.common.hashing import content_hash
from src.common.paths import PROJECT_ROOT


def load_yaml_text(text: str) -> dict[str, Any]:
    return yaml.safe_load(text)


def validate_config_text(text: str) -> RootConfig:
    """Parse+validate YAML text; raises pydantic.ValidationError or yaml.YAMLError on bad input."""
    raw = load_yaml_text(text)
    return parse_config(raw)


def config_content_hash(text: str) -> str:
    """Hash of the parsed+validated config (not the raw text), so formatting-only edits
    (comments, key order, whitespace) do not create a spurious new revision hash."""
    parsed = validate_config_text(text)
    return content_hash(parsed.model_dump(mode="json"))


def load_base_config(path: str | Path = PROJECT_ROOT / "config" / "base.yaml") -> RootConfig:
    text = Path(path).read_text()
    return validate_config_text(text)
