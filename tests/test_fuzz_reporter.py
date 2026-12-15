# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation

"""Replay reporter fuzz seeds without requiring Atheris."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from github_network_audit.reporter import EndpointRecord, NetworkAuditReporter, extract_endpoints_from_run
from tests import fuzz_reporter
from tests.fuzz_reporter import check_report, fuzz_one_input

SEEDS = sorted(Path(__file__).with_name("fuzz_reporter_seeds").glob("*.seed"))


def test_seed_corpus_satisfies_report_contract() -> None:
    """Every checked-in seed must hold under the documented report contract."""
    assert SEEDS
    for seed in SEEDS:
        fuzz_one_input(seed.read_bytes())


def test_collector_skips_non_object_cached_runs(tmp_path: Path) -> None:
    """Malformed cache entries do not stop valid reports from being collected."""
    run_directory = tmp_path / "test-org" / "test-repo" / "runs"
    run_directory.mkdir(parents=True)
    (run_directory / "array.json").write_text("[]", encoding="utf-8")
    (run_directory / "null-jobs.json").write_text('{"jobs": null}', encoding="utf-8")
    (run_directory / "valid.json").write_text(
        '{"jobs": [{"steps": [{"tools": [{"endpoints": [{"domainName": "example.org", "port": "443"}]}]}]}]}',
        encoding="utf-8",
    )

    reporter = NetworkAuditReporter(org="test-org", output_dir=tmp_path)
    endpoints = reporter._collect_all_endpoints()  # pyright: ignore[reportPrivateUsage]  # Test cache recovery.

    assert len(endpoints) == 1
    assert endpoints[0]["domain"] == "example.org"


def test_collector_skips_cached_runs_with_oversized_numeric_ids(tmp_path: Path) -> None:
    """A malformed cached run ID does not stop valid runs from being collected."""
    run_directory = tmp_path / "test-org" / "test-repo" / "runs"
    run_directory.mkdir(parents=True)
    seed = Path(__file__).with_name("fuzz_reporter_seeds") / "report-large-id.seed"
    (run_directory / "oversized-id.json").write_bytes(seed.read_bytes())
    (run_directory / "valid.json").write_text(
        '{"jobs": [{"steps": [{"tools": [{"endpoints": [{"domainName": "example.org", "port": "443"}]}]}]}]}',
        encoding="utf-8",
    )

    reporter = NetworkAuditReporter(org="test-org", output_dir=tmp_path)
    endpoints = reporter._collect_all_endpoints()  # pyright: ignore[reportPrivateUsage]  # Test cache recovery.

    assert len(endpoints) == 1
    assert endpoints[0]["domain"] == "example.org"


def test_fuzz_oracle_accepts_csv_fields_larger_than_default_limit() -> None:
    """A valid report with a long friendly name remains valid CSV."""
    old_field_limit = csv.field_size_limit()
    run_detail = {
        "id": "1",
        "jobs": [
            {
                "steps": [
                    {
                        "tools": [
                            {
                                "endpoints": [
                                    {
                                        "domainName": "example.org",
                                        "port": "443",
                                        "friendlyName": "x" * 131_073,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }

    fuzz_one_input(json.dumps(run_detail).encode())
    assert csv.field_size_limit() == old_field_limit


def test_generate_reports_preserves_surrogates_in_json(tmp_path: Path) -> None:
    """Default report generation writes raw surrogate fields as valid UTF-8 JSON."""
    run_directory = tmp_path / "test-org" / "test-repo" / "runs"
    run_directory.mkdir(parents=True)
    seed = Path(__file__).with_name("fuzz_reporter_seeds") / "report-surrogate.seed"
    (run_directory / "run.json").write_bytes(seed.read_bytes())

    reporter = NetworkAuditReporter(org="test-org", output_dir=tmp_path)
    allowlist = reporter.generate_reports()

    raw = json.loads((reporter.base_dir / "all_endpoints.json").read_text(encoding="utf-8"))
    assert raw[0]["domain"] == "bad\ud800.example"
    assert json.loads((reporter.base_dir / "allowlist.json").read_text(encoding="utf-8")) == allowlist
    assert (reporter.base_dir / "allowlist.csv").exists()
    assert (reporter.base_dir / "allowlist.md").exists()


def test_oracle_rejects_a_wrong_markdown_report(tmp_path: Path) -> None:
    """The report oracle must reject a deliberately corrupted result."""
    run_detail = {
        "id": "1",
        "repo": "org/repo",
        "path": "workflow.yml",
        "jobs": [
            {
                "name": "build",
                "steps": [
                    {
                        "name": "fetch",
                        "tools": [
                            {
                                "name": "git",
                                "endpoints": [
                                    {
                                        "domainName": "example.org",
                                        "port": "443",
                                        "friendlyName": "Example",
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }
    endpoints = extract_endpoints_from_run(run_detail)
    reporter = NetworkAuditReporter(org="test", output_dir=tmp_path)
    allowlist = reporter._build_allowlist(endpoints)  # pyright: ignore[reportPrivateUsage]  # Test report components.
    markdown_path = tmp_path / "allowlist.md"
    csv_path = tmp_path / "allowlist.csv"
    reporter._write_markdown(allowlist, markdown_path)  # pyright: ignore[reportPrivateUsage]  # Test report output.
    reporter._write_csv(allowlist, csv_path)  # pyright: ignore[reportPrivateUsage]  # Test report output.
    markdown = markdown_path.read_bytes().decode("utf-8")
    csv_text = csv_path.read_bytes().decode("utf-8")

    endpoints_json = json.dumps(endpoints)
    allowlist_json = json.dumps(allowlist)
    check_report(run_detail, endpoints, allowlist, markdown, csv_text, endpoints_json, allowlist_json)
    with pytest.raises(AssertionError):
        check_report(run_detail, endpoints, allowlist, "wrong report", csv_text, endpoints_json, allowlist_json)
    with pytest.raises(AssertionError):
        check_report(run_detail, endpoints, allowlist, markdown, csv_text, "[]", allowlist_json)
    with pytest.raises(AssertionError):
        check_report(run_detail, endpoints, allowlist, markdown, csv_text, endpoints_json, "[]")


def test_fuzz_entrypoint_ignores_non_json_bytes() -> None:
    """Malformed byte input is not mistaken for a reporter failure."""
    fuzz_one_input(b"\xff")


def test_numeric_run_id_is_preserved() -> None:
    """Run IDs retain their string representation when extracted."""
    run_detail = {
        "id": 12345,
        "jobs": [
            {
                "steps": [
                    {
                        "tools": [
                            {
                                "endpoints": [
                                    {"domainName": "example.org", "port": "443"},
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }

    fuzz_one_input(json.dumps(run_detail).encode())


@pytest.mark.parametrize("limit", [0, 4300])
def test_large_numeric_id_uses_stable_integer_limit(limit: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large IDs work under either ambient limit, which is always restored."""
    previous_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    data = b'{"id":' + b"1" * 4301 + b',"jobs":[]}'
    try:
        fuzz_one_input(data)
        assert sys.get_int_max_str_digits() == limit

        def fail_oracle(*args: object) -> None:
            raise AssertionError("oracle failure")

        monkeypatch.setattr(fuzz_reporter, "check_report", fail_oracle)
        with pytest.raises(AssertionError, match="oracle failure"):
            fuzz_one_input(data)
        assert sys.get_int_max_str_digits() == limit
    finally:
        sys.set_int_max_str_digits(previous_limit)


def test_oracle_rejects_extractor_that_mutates_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """The oracle derives expected endpoints from an untouched JSON decode."""

    def mutating_extractor(run_detail: dict[str, object]) -> list[EndpointRecord]:
        run_detail.clear()
        return []

    monkeypatch.setattr(
        fuzz_reporter,
        "_reporter_api",
        lambda: (NetworkAuditReporter, mutating_extractor),
    )
    run_detail = {
        "jobs": [
            {
                "steps": [
                    {
                        "tools": [
                            {
                                "endpoints": [
                                    {"domainName": "example.org", "port": "443"},
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }

    with pytest.raises(AssertionError):
        fuzz_one_input(json.dumps(run_detail).encode())


def test_seed_files_are_individual_json_documents() -> None:
    """Each corpus file contains one JSON document."""
    assert SEEDS
    for seed in SEEDS:
        json.loads(seed.read_bytes(), parse_int=str)


def test_fuzz_entrypoint_ignores_deeply_nested_json() -> None:
    """Decoder recursion limits do not terminate the fuzzing campaign."""
    depth = sys.getrecursionlimit() + 100
    data = b"[" * depth + b"0" + b"]" * depth

    fuzz_one_input(data)


def test_fuzz_entrypoint_does_not_hide_reporter_recursion_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recursion errors from the reporter remain visible to the fuzzer."""

    def fail_extractor(_run_detail: dict[str, object]) -> list[dict[str, str]]:
        raise RecursionError("reporter recursion error")

    monkeypatch.setattr(
        fuzz_reporter,
        "_reporter_api",
        lambda: (NetworkAuditReporter, fail_extractor),
    )
    with pytest.raises(RecursionError, match="reporter recursion error"):
        fuzz_one_input(b"{}")


def test_oracle_rejects_actions_expression_domain() -> None:
    """The independent allowlist oracle rejects GitHub Actions expressions."""
    endpoint = {
        "domain": "${{github.event.head_commit.message}}",
        "port": "443",
        "friendly_name": "",
        "process": "",
        "step": "",
        "action": "",
        "job": "",
        "repo": "",
        "workflow": "",
        "run_id": "",
        "egress_policy": "",
    }

    assert fuzz_reporter._expected_allowlist([endpoint]) == []  # pyright: ignore[reportPrivateUsage]  # Test oracle edge case.
