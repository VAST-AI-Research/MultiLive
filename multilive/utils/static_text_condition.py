# SPDX-License-Identifier: Apache-2.0
"""Static-domain text conditioning helpers for multi-view image teachers."""

from __future__ import annotations

STATIC_TEXT_TOKEN = "[Static]"
STATIC_TEXT_PREFIX = f"{STATIC_TEXT_TOKEN} "
STATIC_TEXT_CONDITION_SCHEMA = "static"
RAW_TEXT_CONDITION_SCHEMA = "raw"
SUPPORTED_MV_TEXT_CONDITION_SCHEMAS = (
    STATIC_TEXT_CONDITION_SCHEMA,
    RAW_TEXT_CONDITION_SCHEMA,
)


def add_static_text_prefix(text: str) -> str:
    """Prefix text with the static-domain token exactly once."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str text condition, got {type(text).__name__}")
    if text.lstrip().startswith(STATIC_TEXT_TOKEN):
        raise ValueError(f"Text condition already starts with {STATIC_TEXT_TOKEN!r}")
    return f"{STATIC_TEXT_PREFIX}{text}"
