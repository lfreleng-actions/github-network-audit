# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation

"""Tests for the ``github-network-audit`` command line interface."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

from github_network_audit import cli

# A dumb terminal keeps Rich from splitting option names with ANSI codes.
runner = CliRunner(env={"TERM": "dumb"})


@pytest.fixture(autouse=True)
def reporter_cls() -> Iterator[mock.MagicMock]:
    """Stub the collector and reporter so no test touches the network."""
    with (
        mock.patch.object(cli, "NetworkAuditCollector"),
        mock.patch.object(cli, "NetworkAuditReporter") as reporter,
    ):
        reporter.return_value.generate_reports.return_value = []
        yield reporter


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--help"], ["collect", "report"]),
        (["collect", "--help"], ["--org", "--workers"]),
        (["report", "--help"], ["--output-format", "--output-dir"]),
    ],
)
def test_help(args: list[str], expected: list[str]) -> None:
    """The app and each command print their help and exit cleanly."""
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    for text in expected:
        assert text in result.output


@pytest.mark.parametrize("value", ["all", "json", "csv", "md"])
@pytest.mark.parametrize("transform", [str.lower, str.upper])
def test_report_output_format_accepted(
    tmp_path: Path,
    reporter_cls: mock.MagicMock,
    value: str,
    transform: Callable[[str], str],
) -> None:
    """Each format is accepted in any case and passed on in lower case."""
    result = runner.invoke(
        cli.app,
        ["report", "--output-dir", str(tmp_path), "--output-format", transform(value)],
    )
    assert result.exit_code == 0, result.output
    reporter_cls.return_value.generate_reports.assert_called_once_with(
        output_format=value,
        repo_filter=None,
    )


def test_report_output_format_default(tmp_path: Path, reporter_cls: mock.MagicMock) -> None:
    """Without ``--output-format`` every report format is generated."""
    result = runner.invoke(cli.app, ["report", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    reporter_cls.return_value.generate_reports.assert_called_once_with(
        output_format="all",
        repo_filter=None,
    )


def test_report_output_format_rejected(tmp_path: Path, reporter_cls: mock.MagicMock) -> None:
    """An unknown format is refused by the parser before any work runs."""
    result = runner.invoke(
        cli.app,
        ["report", "--output-dir", str(tmp_path), "--output-format", "xml"],
    )
    assert result.exit_code == 2
    reporter_cls.assert_not_called()
