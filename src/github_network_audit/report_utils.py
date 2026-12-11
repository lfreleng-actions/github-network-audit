# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation

"""Validation and text helpers used by report generation."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def safe_text(value: object) -> str:
    """Return UTF-8-encodable text for display fields."""
    if not isinstance(value, str):
        return ""
    return value.encode("utf-8", errors="replace").decode("utf-8")


def dict_items(value: object, field: str) -> list[dict]:
    """Return dictionary items from an API list, warning about malformed data."""
    if not isinstance(value, list):
        logger.warning("Ignoring malformed %s in run detail", field)
        return []
    items = [item for item in value if isinstance(item, dict)]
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
