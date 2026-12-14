# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation

"""Validation and text helpers used by report generation."""

from __future__ import annotations

import logging
from typing import TypedDict, TypeGuard

logger = logging.getLogger(__name__)

JsonObject = dict[str, object]


class EndpointRecord(TypedDict):
    """Extracted endpoint and its workflow context."""

    domain: str
    port: str
    friendly_name: str
    process: str
    step: str
    action: str
    job: str
    repo: str
    workflow: str
    run_id: str
    egress_policy: str


class AllowlistEntry(TypedDict):
    """Deduplicated endpoint data used by report writers."""

    domain: str
    port: str
    endpoint: str
    friendly_name: str
    processes: list[str]
    repos: list[str]
    repo_count: int
    workflows: list[str]
    actions: list[str]


def is_json_object(value: object) -> TypeGuard[JsonObject]:
    """Return whether a value is a JSON object with string keys."""
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def safe_text(value: object) -> str:
    """Return UTF-8-encodable text for display fields."""
    if not isinstance(value, str):
        return ""
    return value.encode("utf-8", errors="replace").decode("utf-8")


def dict_items(value: object, field: str) -> list[JsonObject]:
    """Return dictionary items from an API list, warning about malformed data."""
    if not isinstance(value, list):
        logger.warning("Ignoring malformed %s in run detail", field)
        return []
    items = [item for item in value if is_json_object(item)]
    if len(items) != len(value):
        logger.warning("Ignoring malformed entries in %s", field)
    return items


def valid_endpoint(domain: object, port: object) -> bool:
    """Check that endpoint values form one safe host:port token."""
    if not isinstance(domain, str) or not domain:
        return False
    if "${{" in domain:
        return False
    try:
        domain.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if any(not char.isprintable() or char.isspace() or char in "|`\\" for char in domain):
        return False
    if not isinstance(port, str) or not port.isascii() or not port.isdecimal():
        return False
    significant_port = port.lstrip("0")
    if not significant_port or len(significant_port) > 5:
        return False
    return 1 <= int(significant_port) <= 65535


_MARKDOWN_ESCAPES = {
    "&": "&amp;",
    "|": "&#124;",
    "<": "&lt;",
    ">": "&gt;",
    "`": "&#96;",
    "\\": "&#92;",
    "*": "&#42;",
    "_": "&#95;",
    "[": "&#91;",
    "]": "&#93;",
    "\r": "&#13;",
    "\n": "&#10;",
}


def escape_markdown_cell(value: str) -> str:
    """Escape characters that could change the structure of a Markdown table."""
    return "".join(_MARKDOWN_ESCAPES.get(char, f"&#{ord(char)};" if not char.isprintable() else char) for char in value)
