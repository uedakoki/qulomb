from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PRODUCER = ROOT / "scripts" / "ci" / "produce_validation_summary.py"
QUALITY_WORKFLOW = ROOT / ".github" / "workflows" / "quality.yml"

spec = importlib.util.spec_from_file_location("produce_validation_summary", PRODUCER)
if spec is None or spec.loader is None:
    raise RuntimeError("could not load validation summary producer")
producer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(producer)

TARGET_SHA = "a" * 40
OTHER_SHA = "b" * 40


def _provenance() -> dict[str, object]:
    return {
        "event_name": "workflow_dispatch",
        "repository": "uedakoki/qulomb",
        "run_attempt": 1,
        "run_id": "1001",
        "run_sha": TARGET_SHA,
        "workflow": "quality",
    }


def _gates() -> dict[str, object]:
    return {
        "classify": {"required": True, "result": "success"},
        "python": {"required": True, "result": "success"},
        "rust": {"required": True, "result": "success"},
    }


def _reference(
    target_sha: str = TARGET_SHA,
    *,
    run_id: str = "1001",
    run_attempt: int = 1,
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "run_attempt": run_attempt,
        "artifact_id": "artifact-1",
        "artifact_name": "backend-evidence-1",
        "target_sha": target_sha,
    }


def _available_backend(target_sha: str = TARGET_SHA) -> dict[str, object]:
    return {
        "required": False,
        "status": "available",
        "reference": _reference(target_sha),
    }


def _summary(backend_records: object) -> dict[str, object]:
    return producer.build_summary(
        TARGET_SHA,
        _provenance(),
        _gates(),
        backend_records,
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )


def test_same_target_backend_reference_is_available_and_kept_as_reference_only() -> None:
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": _reference(),
            },
            "metal": _available_backend(),
        }
    )

    cuda = summary["backends"]["cuda"]
    assert cuda["status"] == "available"
    assert cuda["required"] is True
    assert cuda["reference"] == _reference()
    assert summary["aggregate"] == {
        "green": True,
        "required_failures": [],
        "status": "passed",
    }
    assert summary["producer"]["status"] == "passed"


def test_short_target_sha_is_rejected_as_an_ambiguous_commit() -> None:
    summary = producer.build_summary(
        TARGET_SHA[:7],
        _provenance(),
        _gates(),
        {"cuda": _available_backend(TARGET_SHA[:7])},
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert summary["target_sha"] == TARGET_SHA[:7]
    assert summary["producer"]["status"] == "failed"
    assert summary["aggregate"]["green"] is False
    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert any("target SHA" in error for error in summary["producer"]["errors"])


def test_sha256_length_target_is_rejected_at_this_sha1_ci_boundary() -> None:
    target_sha = "c" * 64
    summary = producer.build_summary(
        target_sha,
        _provenance(),
        _gates(),
        {"cuda": _available_backend(target_sha)},
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert summary["producer"]["status"] == "failed"
    assert summary["aggregate"]["green"] is False
    assert summary["backends"]["cuda"]["status"] == "unavailable"


def test_missing_run_sha_is_rejected_as_invalid_execution_provenance() -> None:
    provenance = _provenance()
    del provenance["run_sha"]

    summary = producer.build_summary(
        TARGET_SHA,
        provenance,
        _gates(),
        {"cuda": _available_backend()},
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert summary["producer"]["status"] == "failed"
    assert summary["aggregate"]["green"] is False
    assert any(
        "run provenance is missing or has an invalid run SHA" in error
        for error in summary["producer"]["errors"]
    )


def test_short_run_sha_is_rejected_as_invalid_execution_provenance() -> None:
    provenance = _provenance()
    provenance["run_sha"] = TARGET_SHA[:7]

    summary = producer.build_summary(
        TARGET_SHA,
        provenance,
        _gates(),
        {"cuda": _available_backend()},
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert summary["producer"]["status"] == "failed"
    assert summary["aggregate"]["green"] is False
    assert any(
        "run provenance is missing or has an invalid run SHA" in error
        for error in summary["producer"]["errors"]
    )


def test_sha256_run_sha_is_rejected_at_this_sha1_ci_boundary() -> None:
    provenance = _provenance()
    provenance["run_sha"] = "c" * 64

    summary = producer.build_summary(
        TARGET_SHA,
        provenance,
        _gates(),
        {"cuda": _available_backend()},
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert summary["producer"]["status"] == "failed"
    assert summary["aggregate"]["green"] is False
    assert any(
        "run provenance is missing or has an invalid run SHA" in error
        for error in summary["producer"]["errors"]
    )


def test_different_target_reference_is_not_available() -> None:
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": _reference(OTHER_SHA),
            }
        }
    )

    cuda = summary["backends"]["cuda"]
    assert cuda["status"] == "unavailable"
    assert cuda["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert "backend:cuda" in summary["aggregate"]["required_failures"]
    assert summary["producer"]["status"] == "failed"
    assert any("does not match" in error for error in summary["producer"]["errors"])


def test_backend_run_id_mismatch_is_unavailable_and_aggregate_cannot_be_green() -> None:
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": _reference(run_id="1002"),
            },
            "metal": {"required": False, "status": "not-run"},
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert "backend:cuda" in summary["aggregate"]["required_failures"]
    assert summary["producer"]["status"] == "failed"
    assert any(
        "run_id does not match summary provenance" in error
        for error in summary["producer"]["errors"]
    )


def test_backend_run_attempt_mismatch_is_unavailable_and_aggregate_cannot_be_green() -> None:
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": _reference(run_attempt=2),
            },
            "metal": {"required": False, "status": "not-run"},
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert "backend:cuda" in summary["aggregate"]["required_failures"]
    assert summary["producer"]["status"] == "failed"
    assert any(
        "run_attempt does not match summary provenance" in error
        for error in summary["producer"]["errors"]
    )


def test_missing_artifact_reference_cannot_become_green() -> None:
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": {"run_id": "1001", "target_sha": TARGET_SHA},
            }
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert summary["producer"]["status"] == "failed"
    assert any("artifact_id" in error for error in summary["producer"]["errors"])


def test_backend_reference_without_run_identity_cannot_become_available() -> None:
    reference = _reference()
    del reference["run_id"]
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": reference,
            }
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert summary["producer"]["status"] == "failed"
    assert any("run identity" in error for error in summary["producer"]["errors"])


def test_artifact_name_without_id_is_not_an_evidence_identity() -> None:
    reference = _reference()
    del reference["artifact_id"]
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": reference,
            }
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert any("artifact_id" in error for error in summary["producer"]["errors"])


def test_available_backend_without_reference_is_not_promoted() -> None:
    summary = _summary(
        {
            "cuda": {"required": True, "status": "available"},
            "metal": {"required": False, "status": "not-run"},
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert "backend:cuda" in summary["aggregate"]["required_failures"]
    assert any("reference is missing" in error for error in summary["producer"]["errors"])


def test_manual_cuda_target_mismatch_is_not_promoted_to_available() -> None:
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": {
                    "run_id": "manual-cuda-1",
                    "run_attempt": 1,
                    "artifact_id": "cuda-host-evidence-1",
                    "artifact_name": "cuda-host-evidence-1",
                    "target_sha": OTHER_SHA,
                },
            }
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False


def test_expired_backend_artifact_is_not_promoted_to_available() -> None:
    reference = _reference()
    reference["expires_at"] = "2026-08-31T23:59:59Z"
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": reference,
            }
        }
    )

    assert summary["backends"]["cuda"]["status"] == "unavailable"
    assert summary["backends"]["cuda"]["reference"] is None
    assert summary["aggregate"]["green"] is False
    assert any("expired" in error for error in summary["producer"]["errors"])


def test_metal_not_run_is_explicit_and_never_available() -> None:
    summary = _summary(
        {
            "metal": {"required": False, "status": "not-run", "reference": None},
        }
    )

    metal = summary["backends"]["metal"]
    assert metal["status"] == "not-run"
    assert metal["reference"] is None
    assert metal["status"] != "available"
    assert summary["producer"]["status"] == "passed"
    assert summary["aggregate"]["green"] is False
    assert summary["aggregate"]["status"] == "failed"
    assert summary["aggregate"]["required_failures"] == []


def test_required_gate_failure_is_reflected_in_aggregate() -> None:
    gates = _gates()
    gates["rust"] = {"required": True, "result": "failure"}
    summary = producer.build_summary(TARGET_SHA, _provenance(), gates, now=datetime.now(UTC))

    assert summary["required_gates"]["rust"]["result"] == "failure"
    assert summary["aggregate"]["green"] is False
    assert summary["aggregate"]["status"] == "failed"


@pytest.mark.parametrize("result", ["failure", "skipped", "cancelled", "unknown"])
def test_required_behavioral_tier_failure_or_skip_is_not_green(result: str) -> None:
    gates = _gates()
    gates["quri_matrix"] = {"required": True, "result": result}

    summary = producer.build_summary(TARGET_SHA, _provenance(), gates, now=datetime.now(UTC))

    assert summary["required_gates"]["quri_matrix"]["result"] == result
    assert summary["aggregate"]["green"] is False
    assert summary["aggregate"]["status"] == "failed"
    assert "gate:quri_matrix" in summary["aggregate"]["required_failures"]


def test_gate_status_alias_is_rejected() -> None:
    gates = _gates()
    gates["python"] = {"required": True, "status": "success"}

    summary = producer.build_summary(
        TARGET_SHA,
        _provenance(),
        gates,
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert summary["required_gates"]["python"]["result"] == "unknown"
    assert "gate:python" in summary["aggregate"]["required_failures"]
    assert summary["producer"]["status"] == "failed"


def test_backend_result_alias_is_rejected() -> None:
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "result": "available",
                "reference": _reference(),
            }
        }
    )

    cuda = summary["backends"]["cuda"]
    assert cuda["status"] == "unknown"
    assert cuda["reference"] == _reference()
    assert "backend:cuda" in summary["aggregate"]["required_failures"]
    assert summary["producer"]["status"] == "failed"


def test_artifact_exists_alias_is_rejected() -> None:
    reference = _reference()
    reference["exists"] = True
    summary = _summary(
        {
            "cuda": {
                "required": True,
                "status": "available",
                "reference": reference,
            }
        }
    )

    cuda = summary["backends"]["cuda"]
    assert cuda["status"] == "unavailable"
    assert cuda["reference"] is None
    assert "backend:cuda" in summary["aggregate"]["required_failures"]
    assert summary["producer"]["status"] == "failed"


def test_output_is_deterministic_for_the_same_inputs(tmp_path: Path) -> None:
    first = _summary({"cuda": {"status": "unavailable"}})
    second = _summary({"cuda": {"status": "unavailable"}})

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            str(PRODUCER),
            "--output",
            str(output),
            "--target-sha",
            TARGET_SHA,
            "--run-sha",
            TARGET_SHA,
            "--run-id",
            "1001",
            "--run-attempt",
            "1",
            "--gate-results-json",
            json.dumps(_gates()),
            "--backend-records-json",
            json.dumps({"metal": {"status": "not-run"}}),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text()) == json.loads(result.stdout)
    assert json.loads(result.stdout)["aggregate"]["green"] is False


def test_cli_gate_results_alias_is_rejected(tmp_path: Path) -> None:
    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            str(PRODUCER),
            "--output",
            str(output),
            "--gates-json",
            json.dumps(_gates()),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "unrecognized arguments: --gates-json" in result.stderr
    assert not output.exists()


def test_workflows_run_and_upload_attempt_bound_transient_summary_after_gates() -> None:
    quality_workflow = QUALITY_WORKFLOW.read_text()
    quality = quality_workflow.split("\n  quality:\n", maxsplit=1)[1].split(
        "\n  metal_build:\n", maxsplit=1
    )[0]
    expected_name = "qulomb-validation-summary-${{ github.run_id }}-${{ github.run_attempt }}"
    expected_path = (
        "${{ runner.temp }}/qulomb-validation-summary-"
        "${{ github.run_id }}-${{ github.run_attempt }}.json"
    )
    expected_output = (
        '"$RUNNER_TEMP/qulomb-validation-summary-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}.json"'
    )

    assert (
        "needs: [classify, docs, python, rust, workflow_lint, msrv, "
        "quri_matrix, ecosystem_audit_rust, ecosystem_audit_python, latest_rust, metal_build]"
        in quality
    )
    assert "produce_validation_summary.py" in quality
    assert "VALIDATION_GATE_RESULTS" in quality
    assert '"docs":{"required":true,"result":"${{ needs.docs.result }}"}' in quality
    assert (
        '"metal_build":{"required":'
        """${{ needs.classify.outputs.metal_required == 'true' }},"""
        '"result":"${{ needs.metal_build.result }}"}' in quality
    )
    assert '"metal":{"required":false,"status":"not-run"}' in quality
    assert "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9" in quality
    assert "if: always()" in quality
    assert "retention-days: 14" in quality
    assert f"name: {expected_name}" in quality
    assert f"path: {expected_path}" in quality
    assert expected_output in quality
    assert quality.index("produce_validation_summary.py") < quality.index("upload-artifact@")
