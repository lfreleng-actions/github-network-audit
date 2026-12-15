# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation

"""Report generation from cached network audit data."""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from .report_utils import (
    AllowlistEntry,
    EndpointRecord,
    dict_items,
    escape_markdown_cell,
    is_json_object,
    safe_text,
    valid_endpoint,
)

logger = logging.getLogger(__name__)


class _EndpointGroup(TypedDict):
    """Mutable values accumulated while deduplicating endpoints."""

    domain: str
    port: str
    friendly_name: str
    processes: set[str]
    repos: set[str]
    workflows: set[str]
    actions: set[str]


def extract_endpoints_from_run(run_detail: object) -> list[EndpointRecord]:
    """Extract network endpoints from a single run detail.

    Args:
        run_detail: Full run detail from StepSecurity API.

    Returns:
        List of endpoint record dicts.
    """
    if not isinstance(run_detail, dict):
        logger.warning("Ignoring non-object run detail")
        return []

    endpoints: list[EndpointRecord] = []
    repo = safe_text(run_detail.get("repo", ""))
    workflow = safe_text(run_detail.get("path", ""))
    run_id = safe_text(str(run_detail.get("id", "")))

    for job in dict_items(run_detail.get("jobs", []), "jobs"):
        job_name = safe_text(job.get("name", ""))
        egress_policy = safe_text(job.get("harden_runner_egress_policy", ""))

        for step in dict_items(job.get("steps", []), "steps"):
            step_name = safe_text(step.get("name", ""))
            action = safe_text(step.get("action", ""))

            for tool in dict_items(step.get("tools", []), "tools"):
                process = safe_text(tool.get("name", ""))

                for ep in dict_items(tool.get("endpoints", []), "endpoints"):
                    domain = ep.get("domainName", "")
                    port = ep.get("port", "")
                    endpoints.append(
                        {
                            "domain": domain if isinstance(domain, str) else "",
                            "port": port if isinstance(port, str) else "",
                            "friendly_name": safe_text(ep.get("friendlyName", "")),
                            "process": process,
                            "step": step_name,
                            "action": action,
                            "job": job_name,
                            "repo": repo,
                            "workflow": workflow,
                            "run_id": run_id,
                            "egress_policy": egress_policy,
                        }
                    )

    return endpoints


class NetworkAuditReporter:
    """Generate reports from cached network audit data."""

    def __init__(self, org: str, output_dir: Path) -> None:
        """Initialize the reporter.

        Args:
            org: GitHub organization name.
            output_dir: Base directory containing cached data.
        """
        self.org = org
        self.base_dir = output_dir / org

    def _collect_all_endpoints(
        self,
        repo_filter: str | None = None,
    ) -> list[EndpointRecord]:
        """Extract endpoints from all cached run detail files.

        Args:
            repo_filter: Limit to a specific repository.

        Returns:
            List of all endpoint records.
        """
        endpoints: list[EndpointRecord] = []

        if not self.base_dir.exists():
            logger.warning("No cached data at %s", self.base_dir)
            return endpoints

        repo_dirs = sorted(self.base_dir.iterdir())
        for repo_dir in repo_dirs:
            if not repo_dir.is_dir():
                continue
            if repo_filter and repo_dir.name != repo_filter:
                continue

            runs_dir = repo_dir / "runs"
            if not runs_dir.exists():
                continue

            for run_file in sorted(runs_dir.glob("*.json")):
                try:
                    run_data = json.loads(
                        run_file.read_text(encoding="utf-8"),
                    )
                    if not isinstance(run_data, dict):
                        logger.warning(
                            "Ignoring non-object run detail in %s",
                            run_file,
                        )
                        continue
                    endpoints.extend(
                        extract_endpoints_from_run(run_data),
                    )
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError, ValueError) as exc:
                    logger.warning(
                        "Error parsing %s: %s",
                        run_file,
                        exc,
                    )

        return endpoints

    def _build_allowlist(
        self,
        endpoints: Sequence[object],
    ) -> list[AllowlistEntry]:
        """Build a deduplicated allowlist from raw endpoints.

        Args:
            endpoints: List of raw endpoint records.

        Returns:
            Sorted, deduplicated allowlist entries.
        """
        seen: dict[tuple[str, str], _EndpointGroup] = {}

        for ep in endpoints:
            if not is_json_object(ep):
                logger.warning("Ignoring malformed endpoint record")
                continue
            domain = ep.get("domain", "")
            port = ep.get("port", "")
            if not isinstance(domain, str) or not isinstance(port, str) or not valid_endpoint(domain, port):
                logger.warning("Ignoring malformed endpoint value")
                continue
            key = (domain, port)
            if key not in seen:
                seen[key] = {
                    "domain": domain,
                    "port": port,
                    "friendly_name": safe_text(ep.get("friendly_name", "")),
                    "processes": set(),
                    "repos": set(),
                    "workflows": set(),
                    "actions": set(),
                }

            entry = seen[key]
            for field, values in (
                ("process", entry["processes"]),
                ("repo", entry["repos"]),
                ("workflow", entry["workflows"]),
                ("action", entry["actions"]),
            ):
                value = safe_text(ep.get(field, ""))
                if value:
                    values.add(value)
            friendly_name = safe_text(ep.get("friendly_name", ""))
            if friendly_name and not entry["friendly_name"]:
                entry["friendly_name"] = friendly_name

        result: list[AllowlistEntry] = []
        for entry in sorted(
            seen.values(),
            key=lambda x: (x["domain"], x["port"]),
        ):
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

    def _write_json(self, data: object, path: Path) -> None:
        """Write data as JSON.

        Args:
            data: Data to write.
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        logger.info("Wrote JSON report: %s", path)

    def _write_csv(self, allowlist: Sequence[AllowlistEntry], path: Path) -> None:
        """Write allowlist as CSV.

        Args:
            allowlist: Deduplicated endpoint entries.
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        output = io.StringIO()
        fieldnames = [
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
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        for entry in allowlist:
            row = {
                **entry,
                "processes": "; ".join(entry["processes"]),
                "repos": "; ".join(entry["repos"]),
                "workflows": "; ".join(entry["workflows"]),
                "actions": "; ".join(entry["actions"]),
            }
            writer.writerow(row)

        path.write_text(output.getvalue(), encoding="utf-8")
        logger.info("Wrote CSV report: %s", path)

    def _write_markdown(
        self,
        allowlist: Sequence[AllowlistEntry],
        path: Path,
    ) -> None:
        """Write allowlist as Markdown with harden-runner config.

        Args:
            allowlist: Deduplicated endpoint entries.
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = [
            "<!--",
            # REUSE-IgnoreStart
            "# SPDX-License-Identifier: Apache-2.0",
            "# SPDX-FileCopyrightText: 2026 The Linux Foundation",
            "-->",
            "",
            # REUSE-IgnoreEnd
            f"# Network Allowlist: {escape_markdown_cell(safe_text(self.org))}",
            "",
            f"Total unique endpoints: **{len(allowlist)}**",
            "",
            "## Harden-Runner Configuration",
            "",
            "Copy this block into your workflow YAML:",
            "",
            "<!-- markdownlint-disable MD046 -->",
            "",
            "```yaml",
            "- uses: step-security/harden-runner@v2",
            "  with:",
            "    egress-policy: block",
            "    allowed-endpoints: >",
        ]

        for entry in allowlist:
            lines.append(f"      {entry['endpoint']}")
        lines.extend(["```", ""])
        lines.append("<!-- markdownlint-enable MD046 -->")
        lines.append("")

        lines.append("## Endpoint Details")
        lines.append("")
        lines.append("| Endpoint | Name | Processes | Repos |")
        lines.append("| -------- | ---- | --------- | ----- |")
        for entry in allowlist:
            procs = ", ".join(entry["processes"])
            lines.append(
                f"| `{entry['endpoint']}` | "
                f"{escape_markdown_cell(entry['friendly_name'])} | "
                f"{escape_markdown_cell(procs)} | {entry['repo_count']} |"
            )
        lines.append("")

        lines.append("## Per-Repository Breakdown")
        lines.append("")
        repo_endpoints: dict[str, list[AllowlistEntry]] = {}
        for entry in allowlist:
            for repo in entry["repos"]:
                if repo not in repo_endpoints:
                    repo_endpoints[repo] = []
                repo_endpoints[repo].append(entry)

        for repo_name in sorted(repo_endpoints):
            short = repo_name.split("/")[-1] if "/" in repo_name else repo_name
            lines.append(f"### {escape_markdown_cell(short)}")
            lines.append("")
            for entry in repo_endpoints[repo_name]:
                procs = ", ".join(entry["processes"])
                lines.append(f"- `{entry['endpoint']}` ({escape_markdown_cell(procs)})")
            lines.append("")

        lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Wrote Markdown report: %s", path)

    def generate_reports(
        self,
        output_format: str = "all",
        repo_filter: str | None = None,
    ) -> list[AllowlistEntry]:
        """Generate reports from cached data.

        Args:
            output_format: One of 'json', 'csv', 'md', or 'all'.
            repo_filter: Limit to a specific repository name.

        Returns:
            The deduplicated allowlist.

        Raises:
            ValueError: If output_format is not recognized.
        """
        valid_formats = {"json", "csv", "md", "all"}
        if output_format not in valid_formats:
            msg = f"Unknown format '{output_format}'. Valid options: {', '.join(sorted(valid_formats))}"
            raise ValueError(msg)

        all_endpoints = self._collect_all_endpoints(
            repo_filter=repo_filter,
        )
        logger.info(
            "Extracted %d endpoint records",
            len(all_endpoints),
        )

        allowlist = self._build_allowlist(all_endpoints)
        logger.info(
            "Built allowlist with %d unique endpoints",
            len(allowlist),
        )

        suffix = f"_{repo_filter}" if repo_filter else ""

        if output_format in ("json", "all"):
            self._write_json(
                all_endpoints,
                self.base_dir / f"all_endpoints{suffix}.json",
            )
            self._write_json(
                allowlist,
                self.base_dir / f"allowlist{suffix}.json",
            )

        if output_format in ("csv", "all"):
            self._write_csv(
                allowlist,
                self.base_dir / f"allowlist{suffix}.csv",
            )

        if output_format in ("md", "all"):
            self._write_markdown(
                allowlist,
                self.base_dir / f"allowlist{suffix}.md",
            )

        return allowlist
