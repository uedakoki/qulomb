#!/usr/bin/env python3
"""Produce a transient, fail-closed validation summary for a CI run.

The input is deliberately small: named gate results and backend records whose
references contain only run/artifact identities and the validation target SHA.
The output is run evidence, not a tracked ledger, backend record, or public
runtime schema.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, cast

# GitHub uses SHA-1 object IDs for this repository.  Abbreviated object IDs
# (and SHA-256 IDs from another object format) are never sufficient evidence
# for a target commit in this CI boundary.
SHA_PATTERN = re.compile(r"^[0-9a-fA-F]+$")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
IDENTITY_SENTINELS = frozenset({"", "-", "?", "n/a", "nil", "none", "null", "unknown"})
GATE_RESULTS = frozenset(
    {
        "action_required",
        "cancelled",
        "failure",
        "neutral",
        "skipped",
        "startup_failure",
        "success",
        "timed_out",
    }
)
BACKEND_STATUSES = frozenset({"available", "failed", "unavailable", "not-run", "unknown"})
DEFAULT_BACKENDS = ("cuda", "metal")


class SummaryError(ValueError):
    """Raised for malformed producer input that cannot be represented safely."""


class _GateSummary(TypedDict):
    required: bool
    result: str


class _BackendSummary(TypedDict):
    reference: dict[str, object] | None
    required: bool
    status: str


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _identity(value: object) -> str | None:
    """Return a canonical, non-placeholder run/artifact identity."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value) if value > 0 else None
    value = _text(value)
    if value is None or value.casefold() in IDENTITY_SENTINELS:
        return None
    if any(character.isspace() for character in value):
        return None
    if value.isdecimal() and int(value) <= 0:
        return None
    return value


def _mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        return None
    return cast(Mapping[str, object], value)


def _sha(value: object) -> str | None:
    value = _text(value)
    if value is None or SHA_PATTERN.fullmatch(value) is None or len(value) != 40:
        return None
    # The all-zero object ID is Git's null/sentinel value, not a commit.
    if set(value) == {"0"}:
        return None
    return value.lower()


def _attempt(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    value = _text(value)
    if value is None or not value.isdecimal():
        return None
    result = int(value)
    return result if result > 0 else None


def _read_json(value: str, *, label: str) -> object:
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise SummaryError(f"{label} is not valid JSON: {error.msg}") from error


def _read_json_file(path: Path, *, label: str) -> object:
    try:
        return _read_json(path.read_text(encoding="utf-8"), label=label)
    except OSError as error:
        raise SummaryError(f"could not read {label} {path}: {error}") from error


def _normalise_gates(value: object) -> tuple[dict[str, _GateSummary], list[str]]:
    entries = _mapping(value)
    if entries is None:
        return {}, ["gate results must be a JSON object"]

    result: dict[str, _GateSummary] = {}
    errors: list[str] = []
    for name in sorted(entries):
        if NAME_PATTERN.fullmatch(name) is None:
            errors.append(f"gate name {name!r} is invalid")
            continue
        entry = _mapping(entries[name])
        if entry is None:
            entry = {"result": entries[name], "required": True}
        required_value = entry.get("required", True)
        required = required_value if isinstance(required_value, bool) else True
        if not isinstance(required_value, bool):
            errors.append(f"gate {name!r} has a non-boolean required flag")
        raw_result = _text(entry.get("result"))
        gate_result = raw_result if raw_result in GATE_RESULTS else "unknown"
        if raw_result not in GATE_RESULTS:
            errors.append(f"gate {name!r} has an invalid result {raw_result!r}")
        result[name] = {"required": required, "result": gate_result}

    if not any(entry["required"] for entry in result.values()):
        errors.append("at least one required gate result is needed")
    return result, errors


def _expiry(value: object) -> datetime | None:
    value = _text(value)
    if value is None:
        return None
    if value.endswith("Z"):
        value = f"{value[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else None


def _utc_now(value: datetime) -> datetime:
    """Return ``value`` in UTC, treating a test-only naive value as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _reference(
    value: object,
    *,
    provenance: Mapping[str, object],
    target_sha: str | None,
    now: datetime,
) -> tuple[dict[str, object] | None, list[str]]:
    reference = _mapping(value)
    if reference is None:
        return None, ["backend reference is missing or not an object"]

    errors: list[str] = []
    run_id = _identity(reference.get("run_id"))
    run_attempt = _attempt(reference.get("run_attempt"))
    artifact_id = _identity(reference.get("artifact_id"))
    artifact_name = _identity(reference.get("artifact_name"))
    binding = _sha(reference.get("target_sha"))
    if run_id is None:
        errors.append("backend reference is missing a run identity")
    if run_attempt is None:
        errors.append("backend reference is missing or has an invalid run attempt")
    if artifact_id is None:
        errors.append("backend reference is missing an artifact_id")
    summary_run_id = _identity(provenance.get("run_id"))
    if run_id is not None and run_id != summary_run_id:
        errors.append(
            "backend reference run_id does not match summary provenance run_id "
            f"({run_id} != {summary_run_id})"
        )
    summary_run_attempt = _attempt(provenance.get("run_attempt"))
    if run_attempt is not None and run_attempt != summary_run_attempt:
        errors.append(
            "backend reference run_attempt does not match summary provenance run_attempt "
            f"({run_attempt} != {summary_run_attempt})"
        )
    if target_sha is None:
        errors.append("validation target SHA is invalid; backend reference cannot be verified")
    elif binding is None:
        errors.append("backend reference is missing a valid validation target SHA")
    elif binding != target_sha:
        errors.append(
            "backend reference target SHA does not match the validation target "
            f"({binding} != {target_sha})"
        )

    if "artifact_exists" in reference:
        artifact_exists = reference["artifact_exists"]
        if not isinstance(artifact_exists, bool):
            errors.append("backend artifact artifact_exists flag must be boolean")
        elif not artifact_exists:
            errors.append("backend artifact is marked missing")
    if "exists" in reference:
        errors.append("backend artifact uses unsupported exists flag")
    expires_at = reference.get("expires_at")
    if expires_at is not None:
        expiry = _expiry(expires_at)
        if expiry is None:
            errors.append("backend artifact expiry is invalid")
        elif expiry <= _utc_now(now):
            errors.append("backend artifact reference is expired")

    if errors:
        return None, errors
    result: dict[str, object] = {
        "run_attempt": run_attempt,
        "run_id": run_id,
        "target_sha": binding,
        "artifact_id": artifact_id,
    }
    if artifact_name is not None:
        result["artifact_name"] = artifact_name
    for key in ("run_url", "artifact_url", "expires_at"):
        text = _text(reference.get(key))
        if text is not None:
            result[key] = text
    return result, []


def _normalise_status(value: object, *, name: str) -> tuple[str, list[str]]:
    raw = _text(value)
    status = raw if raw in BACKEND_STATUSES else None
    if status is None:
        return "unknown", [f"backend {name!r} has an invalid status {raw!r}"]
    return status, []


def _backend_entries(value: object) -> tuple[dict[str, Mapping[str, object]], list[str]]:
    errors: list[str] = []
    if value is None:
        return {name: {"required": False, "status": "not-run"} for name in DEFAULT_BACKENDS}, errors
    entries = _mapping(value)
    if entries is None:
        return {}, ["backend records must be a JSON object"]

    result: dict[str, Mapping[str, object]] = {}
    for name, record in entries.items():
        mapped = _mapping(record)
        if mapped is None:
            errors.append(f"backend {name!r} must be an object")
        else:
            result[name] = mapped
    for name in DEFAULT_BACKENDS:
        result.setdefault(name, {"required": False, "status": "not-run"})
    return result, errors


def _normalise_backends(
    value: object,
    *,
    provenance: Mapping[str, object],
    target_sha: str | None,
    now: datetime,
) -> tuple[dict[str, _BackendSummary], list[str]]:
    entries, errors = _backend_entries(value)
    result: dict[str, _BackendSummary] = {}
    for name in sorted(entries):
        if NAME_PATTERN.fullmatch(name) is None:
            errors.append(f"backend name {name!r} is invalid")
            continue
        record = entries[name]
        status, status_errors = _normalise_status(
            record.get("status"),
            name=name,
        )
        errors.extend(status_errors)
        required_value = record.get("required", False)
        required = required_value if isinstance(required_value, bool) else False
        if not isinstance(required_value, bool):
            errors.append(f"backend {name!r} has a non-boolean required flag")

        reference_value = record.get("reference")
        reference: dict[str, object] | None = None
        if status == "available" or reference_value is not None:
            reference, reference_errors = _reference(
                reference_value,
                provenance=provenance,
                target_sha=target_sha,
                now=now,
            )
            if reference_errors:
                errors.extend(f"backend {name!r}: {error}" for error in reference_errors)
                if status == "available":
                    status = "unavailable"
                reference = None
        if status == "not-run" and reference is not None:
            errors.append(f"backend {name!r} marked not-run has a reference")
            reference = None
        result[name] = _BackendSummary(
            reference=reference,
            required=required,
            status=status,
        )
    return result, errors


def _normalise_provenance(value: object) -> tuple[dict[str, object], list[str]]:
    provenance = _mapping(value)
    if provenance is None:
        return {}, ["run provenance must be a JSON object"]

    result: dict[str, object] = {}
    errors: list[str] = []
    run_id = _identity(provenance.get("run_id"))
    if run_id is None:
        errors.append("run provenance is missing a run identity")
    else:
        result["run_id"] = run_id
    run_attempt = _attempt(provenance.get("run_attempt"))
    if run_attempt is None:
        errors.append("run provenance is missing or has an invalid run attempt")
    else:
        result["run_attempt"] = run_attempt
    run_sha = _sha(provenance.get("run_sha"))
    if run_sha is None:
        errors.append("run provenance is missing or has an invalid run SHA")
    else:
        result["run_sha"] = run_sha
    for key in ("repository", "workflow", "event_name", "run_url"):
        text = _text(provenance.get(key))
        if text is not None:
            result[key] = text
    return result, errors


def build_summary(
    target_sha: str,
    provenance: Mapping[str, object],
    gate_results: object,
    backend_records: object = None,
    *,
    now: datetime | None = None,
) -> dict[str, object]:
    """Build a deterministic summary and never promote unverifiable evidence."""
    target = _sha(target_sha)
    errors = [] if target is not None else ["validation target SHA is missing or invalid"]
    provenance_result, provenance_errors = _normalise_provenance(provenance)
    errors.extend(provenance_errors)
    gates, gate_errors = _normalise_gates(gate_results)
    errors.extend(gate_errors)
    backends, backend_errors = _normalise_backends(
        backend_records,
        provenance=provenance_result,
        target_sha=target,
        now=now if now is not None else datetime.now(UTC),
    )
    errors.extend(backend_errors)

    required_failures = [
        f"gate:{name}"
        for name, entry in gates.items()
        if entry["required"] and entry["result"] != "success"
    ]
    required_failures.extend(
        f"backend:{name}"
        for name, entry in backends.items()
        if entry["required"] and entry["status"] != "available"
    )
    producer_status = "failed" if errors else "passed"
    # ``aggregate`` is the complete-validation view.  Optional backends do
    # not create a required failure, but a not-run/unavailable backend must not
    # make the overall summary look fully validated.  The producer status is
    # kept separate so expected optional manual skips do not fail quality CI.
    incomplete_backends = [
        f"backend:{name}" for name, entry in backends.items() if entry["status"] != "available"
    ]
    green = producer_status == "passed" and not required_failures and not incomplete_backends
    return {
        "aggregate": {
            "green": green,
            "required_failures": sorted(set(required_failures)),
            "status": "passed" if green else "failed",
        },
        "backends": backends,
        "producer": {"errors": sorted(set(errors)), "status": producer_status},
        "provenance": provenance_result,
        "required_gates": gates,
        "target_sha": target if target is not None else _text(target_sha),
    }


def _read_input(path: Path | None, text: str | None, *, label: str, fallback: str) -> object:
    if path is not None:
        return _read_json_file(path, label=label)
    return _read_json(text or fallback, label=label)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-sha", default=None)
    parser.add_argument("--run-sha", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--run-attempt", default=None)
    parser.add_argument("--repository", default=None)
    parser.add_argument("--workflow", default=None)
    parser.add_argument("--event-name", default=None)
    parser.add_argument("--run-url", default=None)
    parser.add_argument("--gate-results-json", default=None)
    parser.add_argument("--gate-results-file", type=Path, default=None)
    parser.add_argument("--backend-records-json", default=None)
    parser.add_argument("--backend-records-file", type=Path, default=None)
    parser.add_argument("--now", default=None)
    return parser


def _parse_now(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = _expiry(value)
    if parsed is None:
        raise SummaryError("--now must be an ISO-8601 timestamp with a timezone")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and write a summary even when a required gate is not green."""
    args = _parser().parse_args(argv)
    try:
        target_sha = (
            args.target_sha
            or os.environ.get("VALIDATION_TARGET_SHA")
            or os.environ.get("GITHUB_SHA", "")
        )
        gates = _read_input(
            args.gate_results_file,
            args.gate_results_json or os.environ.get("VALIDATION_GATE_RESULTS"),
            label="gate results",
            fallback="{}",
        )
        backends = _read_input(
            args.backend_records_file,
            args.backend_records_json or os.environ.get("VALIDATION_BACKEND_RECORDS"),
            label="backend records",
            fallback="null",
        )
        provenance = {
            "event_name": args.event_name or os.environ.get("GITHUB_EVENT_NAME"),
            "repository": args.repository or os.environ.get("GITHUB_REPOSITORY"),
            "run_attempt": args.run_attempt or os.environ.get("GITHUB_RUN_ATTEMPT"),
            "run_id": args.run_id or os.environ.get("GITHUB_RUN_ID"),
            "run_sha": args.run_sha or os.environ.get("GITHUB_SHA"),
            "run_url": args.run_url,
            "workflow": args.workflow or os.environ.get("GITHUB_WORKFLOW"),
        }
        summary = build_summary(
            target_sha,
            provenance,
            gates,
            backends,
            now=_parse_now(args.now),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (OSError, SummaryError) as error:
        print(f"validation summary producer failed: {error}", file=sys.stderr)
        return 2

    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    producer_result = cast(Mapping[str, object], summary["producer"])
    aggregate = cast(Mapping[str, object], summary["aggregate"])
    # Optional backend states affect the transient aggregate, not the quality
    # job's required-gate exit status.  Malformed evidence and required gate
    # failures still fail the producer step while preserving its output file.
    return (
        0
        if producer_result.get("status") == "passed" and not aggregate.get("required_failures")
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
