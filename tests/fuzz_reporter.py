# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation

"""Fuzz the reporter's documented extraction and allowlist contracts."""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if TYPE_CHECKING:
    from github_network_audit.report_utils import JsonObject
    from github_network_audit.reporter import EndpointRecord, NetworkAuditReporter

_SEED_DIR = Path(__file__).with_name("fuzz_reporter_seeds")
_CSV_FIELDS = [
    "endpoint",
    "domain",
    "port",
    "friendly_name",
    "processes",
    "repo_count",
    "repos",
    "workflows",
    "actions",
]
_reporter_api_cache: (
    tuple[
        type[NetworkAuditReporter],
        Callable[[JsonObject], list[EndpointRecord]],
    ]
    | None
) = None


def _reporter_api() -> tuple[
    type[NetworkAuditReporter],
    Callable[[JsonObject], list[EndpointRecord]],
]:
    """Load reporter symbols lazily so Atheris can instrument their module."""
    global _reporter_api_cache
    if _reporter_api_cache is None:
        from github_network_audit.reporter import NetworkAuditReporter, extract_endpoints_from_run

        _reporter_api_cache = (NetworkAuditReporter, extract_endpoints_from_run)
    return _reporter_api_cache


def _text(value: object) -> str:
    """Return UTF-8-safe text for string fields."""
    if not isinstance(value, str):
        return ""
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _expected_endpoints(run_detail: object) -> list[EndpointRecord]:
    """Derive extracted endpoints directly from the decoded API object."""
    if not isinstance(run_detail, dict):
        return []

    repo = _text(run_detail.get("repo", ""))
    workflow = _text(run_detail.get("path", ""))
    run_id = _text(str(run_detail.get("id", "")))
    jobs = run_detail.get("jobs", [])
    if not isinstance(jobs, list):
        return []

    expected: list[EndpointRecord] = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        steps = job.get("steps", [])
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict):
                continue
            tools = step.get("tools", [])
            if not isinstance(tools, list):
                continue
            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                endpoint_list = tool.get("endpoints", [])
                if not isinstance(endpoint_list, list):
                    continue
                for endpoint in endpoint_list:
                    if not isinstance(endpoint, dict):
                        continue
                    domain = endpoint.get("domainName", "")
                    port = endpoint.get("port", "")
                    expected.append(
                        {
                            "domain": domain if isinstance(domain, str) else "",
                            "port": port if isinstance(port, str) else "",
                            "friendly_name": _text(endpoint.get("friendlyName", "")),
                            "process": _text(tool.get("name", "")),
                            "step": _text(step.get("name", "")),
                            "action": _text(step.get("action", "")),
                            "job": _text(job.get("name", "")),
                            "repo": repo,
                            "workflow": workflow,
                            "run_id": run_id,
                            "egress_policy": _text(job.get("harden_runner_egress_policy", "")),
                        }
                    )
    return expected


def _expected_allowlist(endpoints: Sequence[object]) -> list[dict[str, Any]]:
    """Independently build the allowlist specified by the raw endpoint values."""
    from github_network_audit.report_utils import is_json_object

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for endpoint in endpoints:
        if not is_json_object(endpoint):
            continue
        domain = endpoint.get("domain")
        port = endpoint.get("port")
        if (
            not isinstance(domain, str)
            or not isinstance(port, str)
            or not domain
            or "${{" in domain
            or any(not char.isprintable() or char.isspace() or char in "|`\\\\" for char in domain)
            or not port.isascii()
            or not port.isdecimal()
        ):
            continue
        significant_port = port.lstrip("0")
        if not significant_port or len(significant_port) > 5 or int(significant_port) > 65535:
            continue
        key = (domain, port)
        if key not in grouped:
            grouped[key] = {
                "domain": domain,
                "port": port,
                "friendly_name": "",
                "processes": set(),
                "repos": set(),
                "workflows": set(),
                "actions": set(),
            }
        entry = grouped[key]
        if endpoint["friendly_name"] and not entry["friendly_name"]:
            entry["friendly_name"] = endpoint["friendly_name"]
        for field in ("process", "repo", "workflow", "action"):
            value = endpoint[field]
            if value:
                plural = {"process": "processes", "repo": "repos", "workflow": "workflows", "action": "actions"}[field]
                entry[plural].add(value)

    result: list[dict[str, Any]] = []
    for entry in sorted(grouped.values(), key=lambda value: (value["domain"], value["port"])):
        result.append(
            {
                "domain": entry["domain"],
                "port": entry["port"],
                "endpoint": f"{entry['domain']}:{entry['port']}",
                "friendly_name": entry["friendly_name"],
                "processes": sorted(entry["processes"]),
                "repos": sorted(entry["repos"]),
                "repo_count": len(entry["repos"]),
                "workflows": sorted(entry["workflows"]),
                "actions": sorted(entry["actions"]),
            }
        )
    return result


def _markdown_cell(value: str) -> str:
    """Encode table syntax characters without introducing table structure."""
    escapes = {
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
    escaped: list[str] = []
    for char in value:
        if char in escapes:
            escaped.append(escapes[char])
        elif not char.isprintable():
            escaped.append(f"&#{ord(char)};")
        else:
            escaped.append(char)
    return "".join(escaped)


def check_report(
    run_detail: object,
    endpoints: object,
    allowlist: object,
    markdown: str,
    csv_text: str,
    endpoints_json: str,
    allowlist_json: str,
) -> None:
    """Check extraction, deduplication, and rendered report contracts."""
    expected_endpoints = _expected_endpoints(run_detail)
    assert type(endpoints) is list
    assert all(type(endpoint) is dict for endpoint in endpoints)
    assert endpoints == expected_endpoints

    expected_allowlist = _expected_allowlist(expected_endpoints)
    assert type(allowlist) is list
    for entry in allowlist:
        assert type(entry) is dict
        assert type(entry["domain"]) is str
        assert type(entry["port"]) is str
        assert type(entry["endpoint"]) is str
        assert type(entry["friendly_name"]) is str
        assert type(entry["repo_count"]) is int
        for field in ("processes", "repos", "workflows", "actions"):
            assert type(entry[field]) is list
            assert all(type(value) is str for value in entry[field])
    assert allowlist == expected_allowlist

    # The code block is consumed as one whitespace-separated token per line.
    markdown_lines = markdown.splitlines()
    config_marker = "    allowed-endpoints: >"
    assert config_marker in markdown_lines
    block_start = markdown_lines.index(config_marker) + 1
    block_end = markdown_lines.index("```", block_start)
    emitted_endpoints = []
    for line in markdown_lines[block_start:block_end]:
        assert line.startswith("      ")
        token = line[6:]
        assert token and not any(char.isspace() for char in token)
        emitted_endpoints.append(token)
    assert emitted_endpoints == [entry["endpoint"] for entry in expected_allowlist]

    table_header = "| Endpoint | Name | Processes | Repos |"
    assert table_header in markdown_lines
    table_start = markdown_lines.index(table_header) + 2
    table_end = table_start
    while table_end < len(markdown_lines) and markdown_lines[table_end]:
        table_end += 1
    expected_rows = [
        "| "
        f"`{entry['endpoint']}` | "
        f"{_markdown_cell(entry['friendly_name'])} | "
        f"{_markdown_cell(', '.join(entry['processes']))} | "
        f"{entry['repo_count']} |"
        for entry in expected_allowlist
    ]
    rows = markdown_lines[table_start:table_end]
    assert all(row.count("|") == 5 for row in rows)
    assert rows == expected_rows

    repo_endpoints: dict[str, list[dict[str, Any]]] = {}
    for entry in expected_allowlist:
        for repo in entry["repos"]:
            repo_endpoints.setdefault(repo, []).append(entry)
    expected_breakdown = ["## Per-Repository Breakdown", ""]
    for repo_name in sorted(repo_endpoints):
        short = repo_name.split("/")[-1] if "/" in repo_name else repo_name
        expected_breakdown.extend([f"### {_markdown_cell(short)}", ""])
        for entry in repo_endpoints[repo_name]:
            processes = ", ".join(entry["processes"])
            expected_breakdown.append(f"- `{entry['endpoint']}` ({_markdown_cell(processes)})")
        expected_breakdown.append("")
    expected_breakdown.append("")
    breakdown_start = markdown_lines.index("## Per-Repository Breakdown")
    assert markdown_lines[breakdown_start:] == expected_breakdown[:-1]

    # Strict round-tripping also rejects lone surrogates in either report.
    assert markdown.encode("utf-8").decode("utf-8") == markdown
    assert csv_text.encode("utf-8").decode("utf-8") == csv_text
    old_field_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(old_field_limit, len(csv_text)))
        reader = csv.DictReader(io.StringIO(csv_text, newline=""))
        assert reader.fieldnames == _CSV_FIELDS
        csv_rows = list(reader)
    finally:
        csv.field_size_limit(old_field_limit)

    expected_csv = [
        {
            "endpoint": entry["endpoint"],
            "domain": entry["domain"],
            "port": entry["port"],
            "friendly_name": entry["friendly_name"],
            "processes": "; ".join(entry["processes"]),
            "repo_count": str(entry["repo_count"]),
            "repos": "; ".join(entry["repos"]),
            "workflows": "; ".join(entry["workflows"]),
            "actions": "; ".join(entry["actions"]),
        }
        for entry in expected_allowlist
    ]
    assert all(type(row) is dict for row in csv_rows)
    assert csv_rows == expected_csv
    assert json.loads(endpoints_json) == expected_endpoints
    assert json.loads(allowlist_json) == expected_allowlist


def _loads(data: bytes) -> object:
    """Decode JSON within the callback's integer-limit policy."""
    return json.loads(data)


def fuzz_one_input(data: bytes) -> None:
    """Fuzz one JSON-encoded StepSecurity run detail."""
    get_limit = getattr(sys, "get_int_max_str_digits", None)
    set_limit = getattr(sys, "set_int_max_str_digits", None)
    old_limit = get_limit() if get_limit is not None else None
    if set_limit is not None:
        set_limit(0)
    try:
        _fuzz_one_input(data)
    finally:
        if set_limit is not None and old_limit is not None:
            set_limit(old_limit)


def _fuzz_one_input(data: bytes) -> None:
    """Exercise the report with a consistent integer conversion limit."""
    try:
        run_detail = _loads(data)
    except (json.JSONDecodeError, RecursionError, UnicodeDecodeError, ValueError):
        return

    if not isinstance(run_detail, dict):
        return
    reporter_type, extract = _reporter_api()
    endpoints = extract(run_detail)
    reporter = reporter_type(org="fuzz", output_dir=Path(tempfile.gettempdir()))
    allowlist = reporter._build_allowlist(endpoints)  # pyright: ignore[reportPrivateUsage]  # Exercise reporter output.
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        markdown_path = root / "allowlist.md"
        csv_path = root / "allowlist.csv"
        endpoints_path = root / "all_endpoints.json"
        allowlist_path = root / "allowlist.json"
        reporter._write_markdown(allowlist, markdown_path)  # pyright: ignore[reportPrivateUsage]  # Exercise report output.
        reporter._write_csv(allowlist, csv_path)  # pyright: ignore[reportPrivateUsage]  # Exercise report output.
        reporter._write_json(endpoints, endpoints_path)  # pyright: ignore[reportPrivateUsage]  # Exercise JSON output.
        reporter._write_json(allowlist, allowlist_path)  # pyright: ignore[reportPrivateUsage]  # Exercise JSON output.
        check_report(
            _loads(data),
            endpoints,
            allowlist,
            markdown_path.read_bytes().decode("utf-8"),
            csv_path.read_bytes().decode("utf-8"),
            endpoints_path.read_bytes().decode("utf-8"),
            allowlist_path.read_bytes().decode("utf-8"),
        )


def main() -> None:
    """Start libFuzzer when Atheris is installed."""
    arguments = sys.argv[1:]
    seed_directory = None
    if not any(Path(argument).is_file() for argument in arguments):
        seed_directory = tempfile.TemporaryDirectory()
        corpus_path = Path(seed_directory.name)
        for seed in _SEED_DIR.glob("*.seed"):
            (corpus_path / seed.name).write_bytes(seed.read_bytes())
        arguments.append(str(corpus_path))
    import atheris

    instrument_imports = vars(atheris)["instrument_imports"]
    instrument_func = vars(atheris)["instrument_func"]
    with instrument_imports():
        _reporter_api()
    for function in (
        _text,
        _expected_endpoints,
        _expected_allowlist,
        _markdown_cell,
        check_report,
        _loads,
        _fuzz_one_input,
        fuzz_one_input,
    ):
        instrument_func(function)
    atheris.Setup([sys.argv[0], *arguments], fuzz_one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
