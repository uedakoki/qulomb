from __future__ import annotations

import json
import os
import subprocess
from dataclasses import fields
from pathlib import Path

import pytest

from tools.diagnostics import CudaDiagnostic, cli
from tools.diagnostics.cli import probe_cuda
from tools.diagnostics.libraries import resolve_nix_userspace_library
from tools.diagnostics.models import CommandResult, EvidenceResult
from tools.diagnostics.render import render_cuda_human, render_json


def test_cuda_precedence_forced_unavailable_before_feature_disabled(monkeypatch) -> None:
    monkeypatch.setenv("QULOMB_FORCE_CUDA_UNAVAILABLE", "1")
    monkeypatch.setenv("QULOMB_FORCE_CUDA_FEATURE_DISABLED", "1")

    assert probe_cuda().status == "forced_unavailable"


def test_cuda_feature_disabled_precedes_target_os(monkeypatch) -> None:
    monkeypatch.delenv("QULOMB_FORCE_CUDA_UNAVAILABLE", raising=False)
    monkeypatch.setenv("QULOMB_FORCE_CUDA_FEATURE_DISABLED", "1")

    assert probe_cuda().status == "feature_disabled"


def test_nix_userspace_library_rejects_non_nix_paths(tmp_path) -> None:
    library = tmp_path / "libnvrtc.so.13"
    library.touch()

    assert resolve_nix_userspace_library("libnvrtc.so", ld_library_path=str(tmp_path)) is None


def test_cuda_renderers_share_the_typed_result() -> None:
    result = CudaDiagnostic(
        status="runtime_unavailable", cuda_probe_error_code="device_unavailable"
    )

    assert "status: runtime_unavailable" in render_cuda_human(result)
    assert json.loads(render_json(result.as_json()))["status"] == "runtime_unavailable"


def test_cuda_probe_selector_keeps_existing_parity_and_adds_shared_case(monkeypatch) -> None:
    monkeypatch.delenv("QULOMB_FORCE_CUDA_UNAVAILABLE", raising=False)
    monkeypatch.delenv("QULOMB_FORCE_CUDA_FEATURE_DISABLED", raising=False)
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli, "resolve_host_library", lambda _name: Path("/driver/lib.so"))
    monkeypatch.setattr(cli, "resolve_nix_userspace_library", lambda _name: Path("/nix/lib.so"))
    selectors: list[str] = []

    def cargo_probe(filter_name: str, _preload: str, *, nocapture: bool = False) -> CommandResult:
        del nocapture
        selectors.append(filter_name)
        if filter_name != "cuda_":
            return CommandResult(0, "")
        return CommandResult(
            0,
            "\n".join(f"{marker} ok" for marker in cli._PARITY_MARKERS),
        )

    monkeypatch.setattr(cli, "_cargo_probe", cargo_probe)

    assert cli.probe_cuda().status == "available"
    assert selectors == [
        "cuda_runtime_initialization",
        "cuda_baseline_runtime_execution",
        "cuda_",
    ]


def test_justfile_keeps_gpu_recipes_as_thin_delegations() -> None:
    justfile = Path("justfile").read_text(encoding="utf-8")
    assert "awk" not in justfile
    assert not any(line.lstrip().startswith("sed ") for line in justfile.splitlines())
    assert "python3 -m tools.diagnostics cuda-doctor" in justfile
    assert "uv run --locked --no-sync python -m tools.diagnostics test-metal" in justfile
    assert "cuda-probe-raw" not in justfile
    assert "cuda-error-probe-raw" not in justfile
    assert "'{{args}}'" not in justfile


def _metal_runner(
    monkeypatch: pytest.MonkeyPatch, failures: dict[str, int] | None = None, doctor="available"
) -> None:
    failures = failures or {}

    def run(command: list[str], *, env=None) -> CommandResult:
        del env
        if command == ["uv", "python", "find"]:
            return CommandResult(0, "/managed/python3.13")
        if "import qulomb" in command:
            name = "build"
            output = "build output"
        elif "qulomb._metal_diagnostics" in command:
            name = "doctor"
            output = json.dumps({"status": doctor})
        elif "pytest" in command:
            name = "python"
            output = "python output"
        else:
            name = "rust"
            output = "rust output"
        return CommandResult(failures.get(name, 0), output)

    monkeypatch.setattr(cli, "_run", run)


def test_metal_workflow_available_uses_one_typed_result(monkeypatch) -> None:
    _metal_runner(monkeypatch)

    result = cli.run_metal_workflow()

    assert result.exit_status == 0
    assert result.doctor_status == "available"
    assert result.build.exit_status == 0
    assert result.python_tests.exit_status == 0
    assert result.rust_tests.exit_status == 0


@pytest.mark.parametrize(
    ("failures", "doctor", "expected"),
    [
        ({"build": 7}, "available", (7, None, "not_run", None, None)),
        ({}, "runtime_unavailable", (0, 0, "runtime_unavailable", None, None)),
        ({"doctor": 8}, "available", (0, 8, "unknown", None, None)),
        ({"python": 9}, "available", (0, 0, "available", 9, None)),
        ({"rust": 10}, "available", (0, 0, "available", 0, 10)),
    ],
)
def test_metal_workflow_failures_preserve_not_run_fields(
    monkeypatch, failures, doctor, expected
) -> None:
    _metal_runner(monkeypatch, failures, doctor)

    result = cli.run_metal_workflow()

    assert (
        result.build.exit_status,
        result.doctor.exit_status,
        result.doctor_status,
        result.python_tests.exit_status,
        result.rust_tests.exit_status,
    ) == expected
    assert result.exit_status != 0


def test_metal_evidence_reads_typed_workflow_result_not_log(monkeypatch, tmp_path) -> None:
    workflow_path = tmp_path / "workflow.json"
    output_path = tmp_path / "evidence.json"
    workflow_path.write_text(
        json.dumps(
            {
                "build": {"exit_status": 7, "output": "failed", "duration_seconds": 1},
                "doctor": {"exit_status": None, "output": "", "duration_seconds": None},
                "doctor_status": "not_run",
                "python_tests": {"exit_status": None, "output": "", "duration_seconds": None},
                "rust_tests": {"exit_status": None, "output": "", "duration_seconds": None},
                "duration_seconds": 1,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("METAL_TESTS_OUTCOME", raising=False)
    monkeypatch.delenv("METAL_LARGE_STATE_OUTCOME", raising=False)

    assert cli._metal_evidence(workflow_path, output_path) == 1
    record = json.loads(output_path.read_text(encoding="utf-8"))
    assert record["metal_build_exit_status"] == 7
    assert record["metal_doctor_exit_status"] is None
    assert record["metal_doctor_status"] == "not_run"
    assert record["python_metal_tests_exit_status"] is None
    assert record["rust_metal_tests_exit_status"] is None
    assert record["metal_test_exit_status"] is None


@pytest.mark.parametrize(
    ("probe_id", "qubits", "circuit", "shape", "index_rule", "observed"),
    [
        ("CUDA-PROBE-H-001", 1, "H 0", [2], "q0", "h"),
        ("CUDA-PROBE-CNOT-001", 2, "H 0; CNOT 0 1", [4], "i=q0+2*q1", "cnot"),
    ],
)
def test_probe_id_generates_the_canonical_descriptor(
    monkeypatch, probe_id, qubits, circuit, shape, index_rule, observed
) -> None:
    monkeypatch.setattr(cli, "_metadata", lambda: {})
    diagnostic = CudaDiagnostic(
        status="available",
        observed={"cuda_observed_h": "h", "cuda_observed_cnot": "cnot"},
    )

    record = cli._probe_record(probe_id, diagnostic)

    assert record["probe_result"] == "passed"
    assert record["cubecl"] == "0.11.4"
    assert record["status"] == "available"
    assert record["exit_status"] == 0
    assert (record["device"], record["precision"], record["initial_state"]) == (
        "cuda",
        "f32",
        "zero",
    )
    assert (record["qubits"], record["circuit"], record["shape"], record["index_rule"]) == (
        qubits,
        circuit,
        shape,
        index_rule,
    )
    assert record["observed"] == observed
    assert record["command"] == (f"nix develop --command just cuda-probe -- --probe-id {probe_id}")
    assert record["sync_before_readback"] is True


@pytest.mark.parametrize("status", ["available", "forced_unavailable", "runtime_probe_failed"])
def test_unknown_probe_id_is_unknown_even_when_runtime_is_available(monkeypatch, status) -> None:
    monkeypatch.setattr(cli, "_metadata", lambda: {})

    record = cli._probe_record("CUDA-PROBE-UNKNOWN", CudaDiagnostic(status=status))

    assert record["status"] == "unknown"
    assert record["probe_result"] == "unknown"
    assert record["exit_status"] == 2
    assert record["expected"] is None
    assert record["observed"] is None
    assert record["qubits"] is None


@pytest.mark.parametrize(
    ("status", "probe_result"),
    [
        ("forced_unavailable", "skipped"),
        ("feature_disabled", "skipped"),
        ("unsupported_target_os", "skipped"),
        ("runtime_unavailable", "skipped"),
        ("runtime_probe_failed", "failed"),
    ],
)
def test_probe_classification_preserves_unavailable_and_failed_states(
    monkeypatch, status, probe_result
) -> None:
    monkeypatch.setattr(cli, "_metadata", lambda: {})

    record = cli._probe_record("CUDA-PROBE-H-001", CudaDiagnostic(status=status))

    assert record["status"] == status
    assert record["probe_result"] == probe_result
    assert record["exit_status"] == 0
    assert record["environment_availability"] == "unavailable"


def _complete_cuda_inventory_results() -> dict[str, CommandResult]:
    return {
        "nvidia_smi": CommandResult(0, "NVIDIA-SMI 550.54.14 Driver Version: 550.54.14"),
        "gpu_query": CommandResult(0, "NVIDIA GeForce RTX 4090, 550.54.14, 8.9"),
        "nvcc": CommandResult(0, "Cuda compilation tools, release 12.2, V12.2.140"),
        "host_compiler": CommandResult(0, "Apple clang version 17.0.0 (clang-1700.0.13.5)"),
        "rustc": CommandResult(0, "rustc 1.90.0 (abc123 2026-01-01)"),
        "cargo": CommandResult(0, "cargo 1.90.0 (840b83a10 2026-06-30)"),
        "nix": CommandResult(0, "nix (Nix) 2.30.1"),
    }


@pytest.mark.parametrize(
    "component",
    ["nvidia_smi", "gpu_query", "nvcc", "host_compiler", "rustc", "cargo", "nix"],
)
def test_cuda_host_inventory_missing_required_command_is_incomplete(component) -> None:
    results = _complete_cuda_inventory_results()
    results[component] = CommandResult(0, "")

    assert not cli._cuda_host_inventory(results).complete


@pytest.mark.parametrize(
    ("component", "output"),
    [
        ("gpu_query", "NVIDIA GeForce RTX 4090, invalid-driver, 8.9"),
        ("nvcc", "Cuda compilation tools, release 12.2"),
        ("host_compiler", "not a compiler 1.0"),
        ("rustc", "not-rust 1.90.0"),
        ("cargo", "not-cargo 1.90.0"),
        ("nix", "not-nix 2.30.1"),
    ],
)
def test_cuda_host_inventory_invalid_required_value_is_incomplete(component, output) -> None:
    results = _complete_cuda_inventory_results()
    results[component] = CommandResult(0, output)

    assert not cli._cuda_host_inventory(results).complete


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("commit_sha", "null"),
        ("verified_tree", "invalid-tree"),
        ("host", {"os": "", "arch": "arm64"}),
        ("utc", "not-a-timestamp"),
    ],
)
def test_cuda_host_metadata_missing_or_invalid_value_is_incomplete(field, value) -> None:
    metadata = {
        "commit_sha": "a" * 40,
        "verified_tree": "b" * 40,
        "host": {"os": "Linux", "arch": "x86_64"},
        "utc": "2026-09-04T12:00:00Z",
    }
    metadata[field] = value

    assert not cli._host_metadata_complete(metadata)


@pytest.mark.parametrize(
    ("quri_output", "expected_exit", "expected_result"),
    [
        (
            "CUDA-UNITARY-ARBITRARY-001 observed: quri-convert-circuit",
            0,
            "passed",
        ),
        ("1 skipped", 1, "unconfirmed"),
        ("", 1, "unconfirmed"),
    ],
)
def test_cuda_host_evidence_is_complete_and_fail_closed(
    monkeypatch, capsys, quri_output, expected_exit, expected_result
) -> None:
    monkeypatch.setenv("LD_PRELOAD", "/parent/libpreload.so")
    monkeypatch.setattr(
        cli,
        "probe_cuda",
        lambda: CudaDiagnostic(
            status="available",
            cuda_driver_library="/driver/libcuda.so.1",
            cuda_ptxjit_library="/driver/libnvidia-ptxjitcompiler.so.1",
            cuda_nvrtc_library="/nix/store/nvrtc/libnvrtc.so",
            cuda_nvrtc_builtins_library="/nix/store/nvrtc/libnvrtc-builtins.so",
            h_probe_result="passed",
            cnot_probe_result="passed",
            cuda_parity_suite_result="passed",
            observed={
                "cuda_observed_h": "h",
                "cuda_observed_cnot": "cnot",
                **{marker.removesuffix(":"): "observed" for marker in cli._PARITY_MARKERS},
            },
        ),
    )

    commit_sha = "a" * 40
    tree_sha = "b" * 40
    canonical_test_envs: list[dict[str, str] | None] = []

    def run(command: list[str], *, env=None) -> CommandResult:
        if command[:2] == ["git", "status"]:
            return CommandResult(0, "")
        if command == ["git", "rev-parse", "HEAD"]:
            return CommandResult(0, commit_sha)
        if command == ["git", "rev-parse", "HEAD^{tree}"]:
            return CommandResult(0, tree_sha)
        if command == ["nvidia-smi"]:
            return CommandResult(0, "NVIDIA-SMI 550.54.14 Driver Version: 550.54.14")
        if command[:2] == ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap"]:
            return CommandResult(0, "NVIDIA GeForce RTX 4090, 550.54.14, 8.9")
        if command == ["nvcc", "--version"]:
            return CommandResult(0, "Cuda compilation tools, release 12.2, V12.2.140")
        if command == ["c++", "--version"]:
            return CommandResult(0, "Apple clang version 17.0.0 (clang-1700.0.13.5)")
        if command == ["rustc", "--version"]:
            return CommandResult(0, "rustc 1.90.0 (abc123 2026-01-01)")
        if command == ["cargo", "--version"]:
            return CommandResult(0, "cargo 1.90.0 (840b83a10 2026-06-30)")
        if command == ["nix", "--version"]:
            return CommandResult(0, "nix (Nix) 2.30.1")
        if "cuda_error_probe_emits_actual_record" in command:
            probe_id = env["QULOMB_CUDA_ERROR_PROBE_ID"]
            code, category = {
                "CUDA-ERR-INIT-001": ("device_unavailable", "device"),
                "CUDA-ERR-RESOURCE-001": ("resource_allocation_failed", "resource"),
                "CUDA-ERR-RUNTIME-001": ("backend_execution_failed", "runtime"),
            }[probe_id]
            return CommandResult(
                0, f"CUDA-ERROR-PROBE-ACTUAL status=error error_code={code} category={category}"
            )
        if "pytest" in command:
            canonical_test_envs.append(env)
            return CommandResult(0, quri_output)
        if "CUDA-PYTHON-STATEVECTOR-001 observed:" in " ".join(command):
            return CommandResult(0, "CUDA-PYTHON-STATEVECTOR-001 observed: [h]")
        return CommandResult(0, "present")

    monkeypatch.setattr(cli, "_run", run)

    assert cli._host_evidence() == expected_exit
    record = json.loads(capsys.readouterr().out)
    assert record["result"] == expected_result
    assert record["repository_commit"] == commit_sha
    assert record["worktree_tree"] == tree_sha
    assert record["os"]
    assert record["arch"]
    assert record["retrieved_at_utc"].endswith("Z")
    assert record["cubecl"] == "0.11.4"
    assert record["gpu"] == "NVIDIA GeForce RTX 4090"
    assert record["gpu_count"] == 1
    assert record["ordinal"] == 0
    assert record["driver"] == "550.54.14"
    assert record["toolkit"] == "12.2"
    assert record["cuda_compiler"] == "12.2.140"
    assert record["compiler"].startswith("Apple clang version 17.0.0")
    assert record["rust"].startswith("rustc 1.90.0")
    assert record["cargo"].startswith("cargo 1.90.0")
    assert record["nix"].startswith("nix (Nix) 2.30.1")
    assert record["compute_capability"] == "8.9"
    assert record["runtime_libraries"]["driver_library"] == "/driver/libcuda.so.1"
    assert len(record["probe_records"]) == 2
    assert len(record["error_probe_records"]) == 3
    assert record["canonical_python_quri_tests"]["exit_status"] == 0
    assert record["python_smoke"]["status"] == "passed"
    assert len(canonical_test_envs) == 1
    canonical_test_env = canonical_test_envs[0]
    assert canonical_test_env is not None
    assert canonical_test_env["LD_PRELOAD"] == (
        "/driver/libcuda.so.1:/driver/libnvidia-ptxjitcompiler.so.1"
    )


@pytest.mark.parametrize(
    ("exit_status", "output"),
    [
        (
            1,
            "CUDA-ERROR-PROBE-ACTUAL status=error error_code=device_unavailable category=device",
        ),
        (0, ""),
        (
            0,
            "CUDA-ERROR-PROBE-ACTUAL status=error "
            "error_code=device_unavailable category=device\n"
            "CUDA-ERROR-PROBE-ACTUAL status=error "
            "error_code=device_unavailable category=device",
        ),
        (
            0,
            "CUDA-ERROR-PROBE-ACTUAL status=error "
            "error_code=backend_execution_failed category=device",
        ),
        (
            0,
            "CUDA-ERROR-PROBE-ACTUAL status=error error_code=device_unavailable category=runtime",
        ),
    ],
)
def test_cuda_error_probe_failures_report_unknown_status(monkeypatch, exit_status, output) -> None:
    monkeypatch.setattr(cli, "_metadata", lambda: {})
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: CommandResult(exit_status, output))

    result = cli._error_probe_result("CUDA-ERR-INIT-001")

    assert result.exit_status != 0
    assert result.record["actual_status"] == "unknown"
    assert result.record["probe_execution_status"] == "failed"
    assert result.record["verbatim_test_output"] == output


def test_cuda_host_evidence_failure_still_contains_all_required_records(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(cli, "_run", lambda command, **_kwargs: CommandResult(1, "failed"))

    assert cli._host_evidence() == 1
    record = json.loads(capsys.readouterr().out)
    assert record["result"] == "unconfirmed"
    assert record["cuda_doctor"]["exit_status"] is None
    assert len(record["probe_records"]) == 2
    assert len(record["error_probe_records"]) == 3
    assert record["canonical_python_quri_tests"]["exit_status"] is None


@pytest.mark.parametrize(
    ("result", "diagnostic_status", "exit_status", "status"),
    [
        ("passed", "available", 0, "available"),
        ("unconfirmed", "available", 1, "unknown"),
        ("unconfirmed", "runtime_probe_failed", 1, "unknown"),
        ("unconfirmed", "runtime_unavailable", 1, "unavailable"),
        ("unconfirmed", "feature_disabled", 1, "unavailable"),
    ],
)
def test_cuda_host_output_uses_the_same_raw_record_and_direct_status(
    monkeypatch, tmp_path, capsys, result, diagnostic_status, exit_status, status
) -> None:
    record = {
        "schema_version": "qulomb.cuda_host_evidence.v1",
        "result": result,
        "diagnostic_status": diagnostic_status,
        "target_sha": "a" * 40,
        "run_id": "1001",
        "run_attempt": "1",
        "artifact_name": "cuda-host-evidence-1001-1",
        "verbatim_output": 'status: passed\nresult: "failed"\n',
    }
    record_path = tmp_path / "record.json"
    output_path = tmp_path / "github-output"
    monkeypatch.setattr(cli, "_host_evidence_result", lambda: EvidenceResult(record, exit_status))
    monkeypatch.setenv("CUDA_WORKFLOW_RESULT", str(record_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    assert cli._host_evidence() == exit_status
    assert json.loads(capsys.readouterr().out) == record
    assert json.loads(record_path.read_text()) == record
    assert output_path.read_text() == f"status={status}\n"


def test_cuda_host_evidence_does_not_infer_host_gpu_absence_from_driver_failure(
    monkeypatch, capsys
) -> None:
    def run(command: list[str], **_kwargs) -> CommandResult:
        if command == ["nvidia-smi"] or command[:2] == [
            "nvidia-smi",
            "--query-gpu=name,driver_version,compute_cap",
        ]:
            return CommandResult(
                9, "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
            )
        return CommandResult(1, "not available in this execution environment")

    monkeypatch.setattr(cli, "_run", run)

    assert cli._host_evidence() == 1
    record = json.loads(capsys.readouterr().out)
    assert record["result"] == "unconfirmed"
    assert record["host_inventory"]["nvidia_smi"]["exit_status"] == 9
    assert record["reason"] == (
        "NVIDIA driver communication or GPU enumeration was unavailable in this execution "
        "environment; this does not establish that the host has no CUDA GPU"
    )


@pytest.mark.parametrize(
    "gpu_query",
    [
        "NVIDIA GeForce RTX 4090, , 8.9",
        "NVIDIA GeForce RTX 4090, 550.54.14, unknown",
        "NVIDIA GeForce RTX 4090, not-a-driver, 8.9",
    ],
)
def test_cuda_host_evidence_missing_or_invalid_inventory_is_unconfirmed(
    monkeypatch, capsys, gpu_query
) -> None:
    def run(command: list[str], *, env=None) -> CommandResult:
        del env
        if command == ["nvidia-smi"]:
            return CommandResult(0, "NVIDIA-SMI 550.54.14 Driver Version: 550.54.14")
        if command[:2] == ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap"]:
            return CommandResult(0, gpu_query)
        if command == ["nvcc", "--version"]:
            return CommandResult(0, "Cuda compilation tools, release 12.2, V12.2.140")
        if command == ["rustc", "--version"]:
            return CommandResult(0, "rustc 1.90.0 (abc123 2026-01-01)")
        return CommandResult(1, "not run")

    monkeypatch.setattr(cli, "_run", run)

    assert cli._host_evidence() == 1
    record = json.loads(capsys.readouterr().out)
    assert record["result"] == "unconfirmed"
    assert record["host_inventory"]["success_predicate"] is False


def test_command_result_does_not_retain_unused_command() -> None:
    assert [field.name for field in fields(CommandResult)] == ["exit_status", "output"]


@pytest.mark.parametrize(
    "probe_id",
    ["ID with spaces", "ID; touch {marker}", "ID '0", "ID $(touch {marker})", "-leading"],
)
def test_just_cuda_probe_preserves_shell_metacharacters_without_execution(
    tmp_path, probe_id
) -> None:
    marker = tmp_path / "injected"
    value = probe_id.format(marker=marker)
    result = subprocess.run(
        [
            "just",
            "cuda-probe",
            "--",
            f"--probe-id={value}",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ | {"QULOMB_FORCE_CUDA_UNAVAILABLE": "1"},
    )

    assert result.returncode == 2
    assert not marker.exists()


@pytest.mark.parametrize("target", [None, "/caller/cache", "target/nix"])
def test_metal_workflow_respects_uv_python_and_target(monkeypatch, target) -> None:
    monkeypatch.setenv("UV_PYTHON", "3.13")
    if target is None:
        monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    else:
        monkeypatch.setenv("CARGO_TARGET_DIR", target)
    commands = []

    def run(command, *, env=None):
        commands.append((command, env))
        if command == ["uv", "python", "find"]:
            # No python3.13 binary on PATH is needed: uv resolves the request.
            assert os.environ["UV_PYTHON"] == "3.13"
            return CommandResult(0, "/uv/managed/python\n")
        assert env["UV_PYTHON"] == "/uv/managed/python"
        assert env["CARGO_TARGET_DIR"] == (target or str(Path.cwd() / "target/dev"))
        if "qulomb._metal_diagnostics" in command:
            return CommandResult(0, '{"status": "available"}')
        return CommandResult(0, "")

    monkeypatch.setattr(cli, "_run", run)
    assert cli.run_metal_workflow().exit_status == 0
    assert commands[-1][0][:3] == ["cargo", "test", "--locked"]


def test_metal_workflow_python_selection_failure_stops_before_build(monkeypatch) -> None:
    commands = []

    def run(command, *, env=None):
        commands.append(command)
        return CommandResult(127, "uv could not resolve Python")

    monkeypatch.setattr(cli, "_run", run)
    result = cli.run_metal_workflow()
    assert commands == [["uv", "python", "find"]]
    assert result.build.output == "uv could not resolve Python"
    assert result.exit_status == 127
    assert result.doctor.exit_status is None
