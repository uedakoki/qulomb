"""Canonical command implementations for Metal and CUDA diagnostics."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .libraries import resolve_host_library, resolve_nix_userspace_library
from .models import (
    CommandResult,
    CudaDiagnostic,
    CudaHostInventory,
    EvidenceResult,
    MetalStepResult,
    MetalWorkflowResult,
)
from .render import render_cuda_human, render_json

_PARITY_MARKERS = (
    "CUDA-PARITY-21-GATES observed:",
    "CUDA-CANONICAL-BELL observed:",
    "CUDA-CANONICAL-GHZ observed:",
    "CUDA-FUSION-001 observed:",
    "CUDA-UNITARY-ARBITRARY-001 observed:",
)

_ERROR_PROBE_CASES = {
    "CUDA-ERR-INIT-001": (
        "device_unavailable",
        "device",
        "contained pre-context initialization error or panic",
    ),
    "CUDA-ERR-RESOURCE-001": (
        "resource_allocation_failed",
        "resource",
        "contained deterministic CUDA allocation failure",
    ),
    "CUDA-ERR-RUNTIME-001": (
        "backend_execution_failed",
        "runtime",
        "contained post-initialization launch, synchronization, or readback error",
    ),
}


def _run(command: list[str], *, env: dict[str, str] | None = None) -> CommandResult:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    except OSError as exc:
        return CommandResult(127, f"{type(exc).__name__}: {exc}")
    output = result.stdout + result.stderr
    return CommandResult(result.returncode, output.rstrip())


def _cargo_probe(filter_name: str, preload: str, *, nocapture: bool = False) -> CommandResult:
    command = [
        "cargo",
        "test",
        "-p",
        "qulomb-core",
        "--features",
        "cuda",
        filter_name,
        "--",
        "--ignored",
    ]
    if nocapture:
        command.append("--nocapture")
    return _run(command, env=os.environ | {"LD_PRELOAD": preload})


def _field(output: str, key: str) -> str | None:
    prefix = f"{key}: "
    values = [line[len(prefix) :] for line in output.splitlines() if line.startswith(prefix)]
    return values[-1] if values else None


def _observed(output: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for marker in (*_PARITY_MARKERS, "cuda_observed_h:", "cuda_observed_cnot:"):
        matches = [
            line.split(marker, 1)[1].strip() for line in output.splitlines() if marker in line
        ]
        if len(matches) == 1 and matches[0]:
            values[marker.removesuffix(":")] = matches[0]
    return values


def probe_cuda() -> CudaDiagnostic:
    """Classify CUDA availability in the documented precedence order."""
    if os.getenv("QULOMB_FORCE_CUDA_UNAVAILABLE") == "1":
        return CudaDiagnostic(status="forced_unavailable")
    if os.getenv("QULOMB_FORCE_CUDA_FEATURE_DISABLED") == "1":
        return CudaDiagnostic(status="feature_disabled")
    if platform.system() != "Linux":
        return CudaDiagnostic(status="unsupported_target_os")

    driver = resolve_host_library("libcuda.so.1")
    ptxjit = resolve_host_library("libnvidia-ptxjitcompiler.so.1")
    nvrtc = resolve_nix_userspace_library("libnvrtc.so")
    builtins = resolve_nix_userspace_library("libnvrtc-builtins.so")
    if not all((driver, ptxjit, nvrtc, builtins)):
        return CudaDiagnostic(
            status="runtime_unavailable",
            cuda_probe_error_code="device_unavailable",
            cuda_probe_error_stage="pre_context",
            cuda_driver_library=str(driver) if driver else None,
            cuda_ptxjit_library=str(ptxjit) if ptxjit else None,
            cuda_nvrtc_library=str(nvrtc) if nvrtc else None,
            cuda_nvrtc_builtins_library=str(builtins) if builtins else None,
        )
    preload = f"{driver}:{ptxjit}"
    initialization = _cargo_probe("cuda_runtime_initialization", preload)
    if initialization.exit_status:
        return CudaDiagnostic(
            status="runtime_unavailable",
            cuda_probe_error_code="device_unavailable",
            cuda_probe_error_stage="pre_context",
            raw_output=(initialization.output,),
            cuda_driver_library=str(driver),
            cuda_ptxjit_library=str(ptxjit),
            cuda_nvrtc_library=str(nvrtc),
            cuda_nvrtc_builtins_library=str(builtins),
        )
    baseline = _cargo_probe("cuda_baseline_runtime_execution", preload, nocapture=True)
    observed = _observed(baseline.output)
    if baseline.exit_status:
        return CudaDiagnostic(
            status="runtime_probe_failed",
            h_probe_result="failed",
            cnot_probe_result="failed",
            cuda_probe_error_code=_field(baseline.output, "cuda_probe_error_code")
            or "backend_execution_failed",
            cuda_probe_error_stage=_field(baseline.output, "cuda_probe_error_stage") or "runtime",
            observed=observed,
            raw_output=(baseline.output,),
            cuda_driver_library=str(driver),
            cuda_ptxjit_library=str(ptxjit),
            cuda_nvrtc_library=str(nvrtc),
            cuda_nvrtc_builtins_library=str(builtins),
        )
    # Keep the existing cuda_parity_* rows and include the shared
    # backend_conformance target's cuda_gate_ordering_f32 row.
    parity = _cargo_probe("cuda_", preload, nocapture=True)
    parity_observed = _observed(parity.output)
    valid = all(marker.removesuffix(":") in parity_observed for marker in _PARITY_MARKERS)
    return CudaDiagnostic(
        status="available" if parity.exit_status == 0 and valid else "runtime_probe_failed",
        h_probe_result="passed",
        cnot_probe_result="passed",
        cuda_probe_error_code=_field(baseline.output, "cuda_probe_error_code") or "null",
        cuda_probe_error_stage=_field(baseline.output, "cuda_probe_error_stage") or "null",
        cuda_parity_suite_result="passed" if parity.exit_status == 0 and valid else "failed",
        observed=observed | parity_observed,
        raw_output=(baseline.output, parity.output),
        cuda_driver_library=str(driver),
        cuda_ptxjit_library=str(ptxjit),
        cuda_nvrtc_library=str(nvrtc),
        cuda_nvrtc_builtins_library=str(builtins),
    )


def _print_cuda(result: CudaDiagnostic, output_format: str) -> None:
    print(render_json(result.as_json()) if output_format == "json" else render_cuda_human(result))


def _metal_step(command: list[str], *, env: dict[str, str]) -> MetalStepResult:
    start = time.monotonic()
    result = _run(command, env=env)
    return MetalStepResult(
        exit_status=result.exit_status,
        output=result.output,
        duration_seconds=int(time.monotonic() - start),
    )


def run_metal_workflow() -> MetalWorkflowResult:
    """Run the canonical Metal workflow and return one typed result."""
    started = time.monotonic()
    selection = _run(["uv", "python", "find"])
    if selection.exit_status:
        failed = MetalStepResult(exit_status=selection.exit_status, output=selection.output)
        return MetalWorkflowResult(
            build=failed,
            doctor=MetalStepResult(),
            doctor_status="not_run",
            python_tests=MetalStepResult(),
            rust_tests=MetalStepResult(),
            duration_seconds=int(time.monotonic() - started),
        )
    target_env = os.environ | {"UV_PYTHON": selection.output.strip()}
    target_env.setdefault("CARGO_TARGET_DIR", str(Path.cwd() / "target" / "dev"))
    build = _metal_step(
        [
            "uv",
            "run",
            "--locked",
            "--reinstall-package",
            "qulomb",
            "--config-setting=build-args=--features=metal",
            "--group",
            "test",
            "--extra",
            "quri",
            "python",
            "-c",
            "import qulomb",
        ],
        env=target_env,
    )
    if build.exit_status:
        return MetalWorkflowResult(
            build=build,
            doctor=MetalStepResult(),
            doctor_status="not_run",
            python_tests=MetalStepResult(),
            rust_tests=MetalStepResult(),
            duration_seconds=int(time.monotonic() - started),
        )
    doctor = _metal_step(
        [
            "uv",
            "run",
            "--locked",
            "--no-sync",
            "--group",
            "test",
            "python",
            "-m",
            "qulomb._metal_diagnostics",
            "--format",
            "json",
        ],
        env=target_env,
    )
    diagnostic: Any = {}
    if doctor.exit_status == 0:
        with contextlib.suppress(json.JSONDecodeError):
            diagnostic = json.loads(doctor.output)
    doctor_status = (
        str(diagnostic.get("status", "unknown")) if isinstance(diagnostic, dict) else "unknown"
    )
    if doctor.exit_status or doctor_status != "available":
        return MetalWorkflowResult(
            build=build,
            doctor=doctor,
            doctor_status=doctor_status,
            python_tests=MetalStepResult(),
            rust_tests=MetalStepResult(),
            duration_seconds=int(time.monotonic() - started),
        )
    python_tests = _metal_step(
        [
            "uv",
            "run",
            "--locked",
            "--no-sync",
            "--group",
            "test",
            "--extra",
            "quri",
            "pytest",
            "tests",
            "-q",
        ],
        env=target_env,
    )
    if python_tests.exit_status:
        return MetalWorkflowResult(
            build=build,
            doctor=doctor,
            doctor_status=doctor_status,
            python_tests=python_tests,
            rust_tests=MetalStepResult(),
            duration_seconds=int(time.monotonic() - started),
        )
    rust_tests = _metal_step(
        [
            "cargo",
            "test",
            "--locked",
            "--workspace",
            "--features",
            "qulomb-core/metal,qulomb-python/metal",
            "--",
            "--include-ignored",
        ],
        env=target_env,
    )
    return MetalWorkflowResult(
        build=build,
        doctor=doctor,
        doctor_status=doctor_status,
        python_tests=python_tests,
        rust_tests=rust_tests,
        duration_seconds=int(time.monotonic() - started),
    )


def _render_metal_workflow(result: MetalWorkflowResult) -> str:
    lines: list[str] = []
    for name, step in (
        ("metal_build", result.build),
        ("metal_doctor", result.doctor),
        ("python_metal_tests", result.python_tests),
        ("rust_metal_tests", result.rust_tests),
    ):
        if step.exit_status is None:
            continue
        lines.append(f"== {name} ==")
        if step.output:
            lines.append(step.output)
        lines.extend(
            (
                f"{name}_duration_seconds: {step.duration_seconds}",
                f"{name}_exit_status: {step.exit_status}",
            )
        )
        if name == "metal_doctor":
            lines.append(f"metal_doctor_status: {result.doctor_status}")
    lines.append(f"test_metal_duration_seconds: {result.duration_seconds}")
    return "\n".join(lines)


def test_metal() -> int:
    """Run and render the canonical Metal workflow from one typed result."""
    result = run_metal_workflow()
    print(_render_metal_workflow(result))
    if configured_output := os.getenv("METAL_WORKFLOW_RESULT"):
        Path(configured_output).write_text(render_json(result.as_json()) + "\n", encoding="utf-8")
    return result.exit_status


def _git_value(*args: str) -> str:
    result = _run(["git", *args])
    return result.output if result.exit_status == 0 else "null"


def _metadata() -> dict[str, Any]:
    dirty = bool(_run(["git", "status", "--porcelain=v1", "--untracked-files=all"]).output)
    return {
        "commit_sha": _git_value("rev-parse", "HEAD"),
        "verified_tree": _git_value("rev-parse", "HEAD^{tree}"),
        "commit_dirty": dirty,
        "host": {"os": platform.system(), "arch": platform.machine()},
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
    }


def _canonical_host_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Map legacy diagnostic metadata to the CUDA host-evidence vocabulary."""
    host = metadata.get("host")
    host_values = host if isinstance(host, dict) else {}
    return {
        "repository_commit": metadata.get("repository_commit", metadata.get("commit_sha")),
        "worktree_tree": metadata.get("worktree_tree", metadata.get("verified_tree")),
        "os": metadata.get("os", host_values.get("os")),
        "arch": metadata.get("arch", host_values.get("arch")),
        "retrieved_at_utc": metadata.get("retrieved_at_utc", metadata.get("utc")),
    }


def _host_metadata_complete(metadata: dict[str, Any]) -> bool:
    """Return whether all canonical repository and host metadata are valid."""
    canonical = _canonical_host_metadata(metadata)
    commit = canonical["repository_commit"]
    tree = canonical["worktree_tree"]
    timestamp = canonical["retrieved_at_utc"]
    timestamp_valid = False
    if isinstance(timestamp, str):
        try:
            datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
        else:
            timestamp_valid = True
    return (
        isinstance(commit, str)
        and re.fullmatch(r"[0-9a-f]{40}", commit) is not None
        and isinstance(tree, str)
        and re.fullmatch(r"[0-9a-f]{40}", tree) is not None
        and isinstance(canonical["os"], str)
        and bool(canonical["os"].strip())
        and isinstance(canonical["arch"], str)
        and bool(canonical["arch"].strip())
        and timestamp_valid
    )


def _probe_record(
    probe_id: str,
    diagnostic: CudaDiagnostic,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    canonical = {
        "CUDA-PROBE-H-001": (
            ("cuda", "f32", 1, "zero", "H 0"),
            "[0.7071067812+0i, 0.7071067812+0i]",
            [2],
            "q0",
            "cuda_observed_h",
        ),
        "CUDA-PROBE-CNOT-001": (
            ("cuda", "f32", 2, "zero", "H 0; CNOT 0 1"),
            "[0.7071067812+0i, 0+0i, 0+0i, 0.7071067812+0i]",
            [4],
            "i=q0+2*q1",
            "cuda_observed_cnot",
        ),
    }
    specification = canonical.get(probe_id)
    valid = specification is not None
    device, precision, qubits, initial_state, circuit = (
        specification[0] if specification is not None else (None,) * 5
    )
    expected, shape, index_rule, observed_key = (
        specification[1:] if specification is not None else (None, None, None, "")
    )
    status = diagnostic.status if valid else "unknown"
    available = valid and diagnostic.available and observed_key in diagnostic.observed
    skipped_statuses = {
        "forced_unavailable",
        "feature_disabled",
        "unsupported_target_os",
        "runtime_unavailable",
    }
    probe_result = (
        "unknown"
        if not valid
        else "passed"
        if available
        else "failed"
        if status == "runtime_probe_failed"
        else "skipped"
        if status in skipped_statuses
        else "unknown"
    )
    command = [
        "nix",
        "develop",
        "--command",
        "just",
        "cuda-probe",
        "--",
        "--probe-id",
        probe_id,
    ]
    skip_reason = (
        f"CUDA probe is not applicable: cuda-doctor status is {status}."
        if valid and probe_result == "skipped"
        else None
    )
    return {
        "schema_version": "qulomb.cuda_feasibility.v1",
        "record_kind": "per_probe",
        "probe_id": probe_id,
        "device": device,
        "precision": precision,
        "qubits": qubits,
        "initial_state": initial_state,
        "circuit": circuit,
        "status": status,
        "diagnostic_status": status,
        "repository": "uedakoki/qulomb",
        "issue": 269,
        "command": shlex.join(command),
        "probe_result": probe_result,
        "exit_status": 0 if valid else 2,
        "expected": expected,
        "observed": diagnostic.observed.get(observed_key),
        "shape": shape,
        "endian": "little",
        "index_rule": index_rule,
        "atol": 1e-5,
        "rtol": 1e-5,
        "sync_before_readback": True,
        "h_probe_result": diagnostic.h_probe_result or "skipped",
        "cnot_probe_result": diagnostic.cnot_probe_result or "skipped",
        "error_stage": diagnostic.cuda_probe_error_stage,
        "error_code": diagnostic.cuda_probe_error_code,
        "environment_availability": "available"
        if available
        else "unavailable"
        if valid and status in skipped_statuses | {"runtime_probe_failed"}
        else "unknown",
        "cubecl": "0.11.0",
        "runtime": "cubecl::cuda::CudaRuntime",
        "reason": (
            "unsupported canonical probe ID" if not valid else f"cuda-doctor status: {status}"
        ),
        "skip_reason": skip_reason,
        **(_metadata() if metadata is None else metadata),
    }


def parity_evidence(
    diagnostic: CudaDiagnostic,
    *,
    metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Build the parity record from the typed doctor result."""
    result = (
        "passed"
        if diagnostic.available
        else "skipped"
        if diagnostic.status
        in {
            "forced_unavailable",
            "feature_disabled",
            "unsupported_target_os",
            "runtime_unavailable",
        }
        else "failed"
    )
    record = {
        "schema_version": "qulomb.cuda_parity_evidence.v1",
        "record_kind": "cuda_parity",
        "status": diagnostic.status,
        "probe_result": result,
        **(_metadata() if metadata is None else metadata),
        "fixed_seed": 0,
        "precision": "f32",
        "little_endian": True,
        "atol": 1e-5,
        "rtol": 1e-5,
        "sync_before_readback": True,
        "reason": "cuda-doctor full parity suite passed"
        if result == "passed"
        else f"cuda-doctor status: {diagnostic.status}",
        "probes": [
            {
                "id": marker.removesuffix(" observed:"),
                "observed": diagnostic.observed.get(marker.removesuffix(":")),
            }
            for marker in _PARITY_MARKERS
        ],
    }
    return record, 0 if result == "passed" else 1


def _error_probe_result(
    probe_id: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> EvidenceResult:
    if probe_id not in _ERROR_PROBE_CASES:
        return EvidenceResult(
            {"probe_id": probe_id, "reason": "unsupported CUDA error probe ID"}, 2
        )
    expected_code, expected_category, observation_condition = _ERROR_PROBE_CASES[probe_id]
    command = [
        "cargo",
        "test",
        "-p",
        "qulomb-core",
        "--features",
        "cuda",
        "cuda_error_probe_emits_actual_record",
        "--",
        "--nocapture",
    ]
    result = _run(command, env=os.environ | {"QULOMB_CUDA_ERROR_PROBE_ID": probe_id})
    actual = [
        line for line in result.output.splitlines() if line.startswith("CUDA-ERROR-PROBE-ACTUAL ")
    ]
    tokens = (
        dict(token.split("=", 1) for token in actual[-1].split()[1:] if "=" in token)
        if len(actual) == 1
        else {}
    )
    passed = (
        result.exit_status == 0
        and tokens.get("status") == "error"
        and tokens.get("error_code") == expected_code
        and tokens.get("category") == expected_category
    )
    record = {
        "schema_version": "qulomb.cuda_error_probe.v1",
        "record_kind": "cuda_error_probe",
        "probe_id": probe_id,
        "observation_condition": observation_condition,
        "expected_status": "error",
        "actual_status": "error" if passed else "unknown",
        "expected_error_code": expected_code,
        "observed_error_code": tokens.get("error_code"),
        "expected_category": expected_category,
        "observed_category": tokens.get("category"),
        "no_fallback": True,
        "probe_execution_status": "passed" if passed else "failed",
        "command_exit_status": result.exit_status,
        "reason": (
            "expected contained CUDA error was observed"
            if passed
            else "CUDA error probe output was missing, duplicated, or did not match"
        ),
        **(_metadata() if metadata is None else metadata),
        "verbatim_test_output": result.output,
    }
    return EvidenceResult(record, 0 if passed else 1)


def _error_probe(probe_id: str) -> int:
    result = _error_probe_result(probe_id)
    if result.exit_status == 2:
        print(result.record["reason"], file=sys.stderr)
    else:
        print(render_json(result.record))
    return result.exit_status


def _unrun_error_probe(
    probe_id: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> EvidenceResult:
    expected_code, expected_category, observation_condition = _ERROR_PROBE_CASES[probe_id]
    return EvidenceResult(
        {
            "schema_version": "qulomb.cuda_error_probe.v1",
            "record_kind": "cuda_error_probe",
            "probe_id": probe_id,
            "observation_condition": observation_condition,
            "expected_status": "error",
            "actual_status": "unknown",
            "expected_error_code": expected_code,
            "observed_error_code": None,
            "expected_category": expected_category,
            "observed_category": None,
            "no_fallback": True,
            "probe_execution_status": "not_run",
            "command_exit_status": None,
            "reason": "CUDA host prerequisites were not established",
            **(_metadata() if metadata is None else metadata),
            "verbatim_test_output": "",
        },
        1,
    )


def _python_smoke_result(diagnostic: CudaDiagnostic) -> EvidenceResult:
    if (
        not diagnostic.available
        or not diagnostic.cuda_driver_library
        or not diagnostic.cuda_ptxjit_library
    ):
        return EvidenceResult(
            {
                "schema_version": "qulomb.cuda_python_smoke.v1",
                "probe_id": "CUDA-PYTHON-STATEVECTOR-001",
                "status": "skipped",
                "exit_status": None,
                "reason": f"cuda-doctor status: {diagnostic.status}",
                "precision": "f32",
                "no_fallback": True,
            },
            1,
        )
    code = (
        "import numpy as np; from qulomb import CircuitBuilder, Simulator; "
        "circuit = CircuitBuilder(1).h(0).build(); "
        'result = Simulator(device="cuda", precision="f32").run(circuit).to_numpy(); '
        "expected = np.array([2**-0.5, 2**-0.5], dtype=np.complex64); "
        "np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5); "
        'print("CUDA-PYTHON-STATEVECTOR-001 observed:", result.tolist())'
    )
    result = _run(
        [
            "uv",
            "run",
            "--locked",
            "--no-sync",
            "--group",
            "test",
            "--extra",
            "quri",
            "python",
            "-c",
            code,
        ],
        env=os.environ
        | {"LD_PRELOAD": f"{diagnostic.cuda_driver_library}:{diagnostic.cuda_ptxjit_library}"},
    )
    return EvidenceResult(
        {
            "schema_version": "qulomb.cuda_python_smoke.v1",
            "probe_id": "CUDA-PYTHON-STATEVECTOR-001",
            "status": "passed" if result.exit_status == 0 else "failed",
            "exit_status": result.exit_status,
            "precision": "f32",
            "no_fallback": True,
            "observed": _field(result.output, "CUDA-PYTHON-STATEVECTOR-001 observed"),
            "verbatim_test_output": result.output,
        },
        result.exit_status,
    )


def _python_smoke(diagnostic: CudaDiagnostic) -> int:
    result = _python_smoke_result(diagnostic)
    print(render_json(result.record))
    return result.exit_status


def _nonempty(value: str) -> str | None:
    """Return a trimmed value unless it is empty or an unavailable marker."""
    value = value.strip()
    return value if value and value.lower() not in {"null", "missing", "unknown", "n/a"} else None


def _parse_gpu_query(output: str) -> tuple[tuple[str, str, str], ...] | None:
    """Parse strict ``nvidia-smi`` CSV rows into GPU, driver, and CC values."""
    rows: list[tuple[str, str, str]] = []
    for row in csv.reader(io.StringIO(output)):
        if not row or not any(cell.strip() for cell in row):
            continue
        if len(row) != 3:
            return None
        values = tuple(_nonempty(cell) for cell in row)
        if any(value is None for value in values):
            return None
        gpu, driver, compute_capability = values
        if not re.fullmatch(r"\d+(?:\.\d+)+", driver or ""):
            return None
        if not re.fullmatch(r"\d+\.\d+", compute_capability or ""):
            return None
        rows.append((gpu or "", driver or "", compute_capability or ""))
    return tuple(rows) if rows else None


def _parse_toolkit(output: str) -> str | None:
    """Extract the CUDA toolkit release from ``nvcc --version`` output."""
    if not re.search(r"(?:nvcc|cuda compilation tools)", output, re.IGNORECASE):
        return None
    match = re.search(r"\brelease\s+(\d+(?:\.\d+)+)\b", output, re.IGNORECASE)
    return match.group(1) if match else None


def _parse_compiler(output: str) -> str | None:
    """Extract the host C++ compiler identity from ``c++ --version`` output."""
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    compiler_marker = re.compile(
        r"(?:apple\s+(?:clang|llvm)|c\+\+|g\+\+|gcc|clang|llvm)(?:\s|\(|$)",
        re.IGNORECASE,
    )
    return (
        first_line if compiler_marker.match(first_line) and re.search(r"\d", first_line) else None
    )


def _parse_cuda_compiler(output: str) -> str | None:
    """Extract the CUDA compiler version from ``nvcc --version`` output."""
    if not re.search(r"(?:nvcc|cuda compilation tools)", output, re.IGNORECASE):
        return None
    match = re.search(r"\bV(\d+(?:\.\d+)+)\b", output)
    return match.group(1) if match else None


def _parse_rust(output: str) -> str | None:
    """Extract the Rust compiler identity from ``rustc --version`` output."""
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    return first_line if re.match(r"^rustc\s+\S+", first_line) else None


def _parse_cargo(output: str) -> str | None:
    """Extract the Cargo version from ``cargo --version`` output."""
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    return first_line if re.match(r"^cargo\s+\S+", first_line) else None


def _parse_nix(output: str) -> str | None:
    """Extract the Nix version/revision from ``nix --version`` output."""
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    return first_line if re.match(r"^nix(?:\s|\()[^\n]*\d", first_line, re.IGNORECASE) else None


def _cuda_host_inventory(results: dict[str, CommandResult]) -> CudaHostInventory:
    """Build normalized CUDA host provenance from captured command results."""
    rows = _parse_gpu_query(results["gpu_query"].output)
    first_row = rows[0] if rows else (None, None, None)
    return CudaHostInventory(
        nvidia_smi=results["nvidia_smi"],
        gpu_query=results["gpu_query"],
        nvcc=results["nvcc"],
        host_compiler=results["host_compiler"],
        rustc=results["rustc"],
        cargo=results["cargo"],
        nix=results["nix"],
        gpu=first_row[0],
        gpu_count=len(rows) if rows else None,
        ordinal=0 if rows else None,
        compute_capability=first_row[2],
        driver=first_row[1],
        toolkit=_parse_toolkit(results["nvcc"].output),
        cuda_compiler=_parse_cuda_compiler(results["nvcc"].output),
        compiler=_parse_compiler(results["host_compiler"].output),
        rust=_parse_rust(results["rustc"].output),
        cargo_version=_parse_cargo(results["cargo"].output),
        nix_version=_parse_nix(results["nix"].output),
    )


def _host_inventory_record(inventory: CudaHostInventory) -> dict[str, Any]:
    """Render command-level host inventory without conflating driver path and version."""
    return {
        "success_predicate": inventory.complete,
        "nvidia_smi": {
            "exit_status": inventory.nvidia_smi.exit_status,
            "raw": inventory.nvidia_smi.output,
        },
        "gpu_query": {
            "exit_status": inventory.gpu_query.exit_status,
            "raw": inventory.gpu_query.output,
        },
        "nvcc": {
            "exit_status": inventory.nvcc.exit_status,
            "raw": inventory.nvcc.output,
        },
        "host_compiler": {
            "exit_status": inventory.host_compiler.exit_status,
            "raw": inventory.host_compiler.output,
        },
        "rustc": {
            "exit_status": inventory.rustc.exit_status,
            "raw": inventory.rustc.output,
        },
        "cargo": {
            "exit_status": inventory.cargo.exit_status,
            "raw": inventory.cargo.output,
        },
        "nix": {
            "exit_status": inventory.nix.exit_status,
            "raw": inventory.nix.output,
        },
        "nvidia_smi_raw": inventory.nvidia_smi.output,
        "gpu_query_csv_raw": inventory.gpu_query.output,
        "nvcc_version_raw": inventory.nvcc.output,
        "host_compiler_raw": inventory.host_compiler.output,
        "rustc_version_raw": inventory.rustc.output,
        "cargo_version_raw": inventory.cargo.output,
        "nix_version_raw": inventory.nix.output,
    }


def _cuda_host_evidence_reason(
    *, passed: bool, diagnostic: CudaDiagnostic, inventory: CudaHostInventory
) -> str:
    """Explain a host-gate result without inferring host hardware absence."""
    if passed:
        return "all required CUDA host gates passed"
    if inventory.nvidia_smi.exit_status != 0 or inventory.gpu_query.exit_status != 0:
        return (
            "NVIDIA driver communication or GPU enumeration was unavailable in this execution "
            "environment; this does not establish that the host has no CUDA GPU"
        )
    if not diagnostic.available:
        return f"cuda-doctor did not establish runtime availability: {diagnostic.status}"
    return "one or more required CUDA host gates did not pass"


def _host_evidence_result() -> EvidenceResult:
    build_command = [
        "uv",
        "run",
        "--locked",
        "--reinstall-package",
        "qulomb",
        "--config-setting=build-args=--features=cuda",
        "--group",
        "test",
        "--extra",
        "quri",
        "python",
        "-c",
        "import qulomb",
    ]
    build = _run(build_command)
    diagnostic = probe_cuda() if build.exit_status == 0 else CudaDiagnostic(status="unknown")
    inventory_results = {
        "nvidia_smi": _run(["nvidia-smi"]),
        "gpu_query": _run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        "nvcc": _run(["nvcc", "--version"]),
        "host_compiler": _run(["c++", "--version"]),
        "rustc": _run(["rustc", "--version"]),
        "cargo": _run(["cargo", "--version"]),
        "nix": _run(["nix", "--version"]),
    }
    inventory = _cuda_host_inventory(inventory_results)
    inventory_valid = inventory.complete
    metadata = _metadata()
    host_metadata = _canonical_host_metadata(metadata)
    host_metadata_valid = _host_metadata_complete(metadata)
    canonical_test_command = [
        "env",
        "QULOMB_CUDA_HOST_EVIDENCE=1",
        "uv",
        "run",
        "--locked",
        "--reinstall-package",
        "qulomb",
        "--config-setting=build-args=--features=cuda",
        "--group",
        "test",
        "--extra",
        "quri",
        "pytest",
        "tests",
        "-q",
        "-s",
    ]
    if diagnostic.available and inventory_valid:
        canonical_tests = _run(
            canonical_test_command,
            env=os.environ
            | {"LD_PRELOAD": f"{diagnostic.cuda_driver_library}:{diagnostic.cuda_ptxjit_library}"},
        )
        smoke = _python_smoke_result(diagnostic)
        errors = [
            _error_probe_result(probe_id, metadata=metadata)
            for probe_id in (
                "CUDA-ERR-INIT-001",
                "CUDA-ERR-RESOURCE-001",
                "CUDA-ERR-RUNTIME-001",
            )
        ]
    else:
        canonical_tests = CommandResult(1, "not run: CUDA host prerequisites were not established")
        smoke = _python_smoke_result(diagnostic)
        errors = [
            _unrun_error_probe(probe_id, metadata=metadata)
            for probe_id in (
                "CUDA-ERR-INIT-001",
                "CUDA-ERR-RESOURCE-001",
                "CUDA-ERR-RUNTIME-001",
            )
        ]
    quri_arbitrary_arity_observed = _observed(canonical_tests.output).get(
        "CUDA-UNITARY-ARBITRARY-001 observed"
    )
    parity_record, parity_exit = parity_evidence(diagnostic, metadata=metadata)
    probe_records = [
        _probe_record(probe_id, diagnostic, metadata=metadata)
        for probe_id in ("CUDA-PROBE-H-001", "CUDA-PROBE-CNOT-001")
    ]
    passed = (
        build.exit_status == 0
        and inventory_valid
        and host_metadata_valid
        and diagnostic.available
        and parity_exit == 0
        and all(probe["probe_result"] == "passed" for probe in probe_records)
        and canonical_tests.exit_status == 0
        and quri_arbitrary_arity_observed is not None
        and smoke.exit_status == 0
        and all(error.exit_status == 0 for error in errors)
    )
    record: dict[str, Any] = {
        "schema_version": "qulomb.cuda_host_evidence.v1",
        "record_kind": "cuda_host_evidence",
        "backend": "cuda",
        **metadata,
        **host_metadata,
        "target_sha": os.getenv("VALIDATION_TARGET_SHA", os.getenv("GITHUB_SHA", "null")),
        "run_id": os.getenv("VALIDATION_RUN_ID", os.getenv("GITHUB_RUN_ID", "null")),
        "run_attempt": os.getenv("VALIDATION_RUN_ATTEMPT", os.getenv("GITHUB_RUN_ATTEMPT", "null")),
        "artifact_name": os.getenv("VALIDATION_ARTIFACT_NAME", "null"),
        "diagnostic_status": diagnostic.status,
        "result": "passed" if passed else "unconfirmed",
        "reason": _cuda_host_evidence_reason(
            passed=passed, diagnostic=diagnostic, inventory=inventory
        ),
        "no_fallback": True,
        "cubecl": "0.11.0",
        "runtime": "cubecl::cuda::CudaRuntime",
        "runtime_libraries": {
            "driver_library": diagnostic.cuda_driver_library,
            "ptxjit": diagnostic.cuda_ptxjit_library,
            "nvrtc": diagnostic.cuda_nvrtc_library,
            "nvrtc_builtins": diagnostic.cuda_nvrtc_builtins_library,
        },
        "gpu": inventory.gpu,
        "gpu_count": inventory.gpu_count,
        "ordinal": inventory.ordinal,
        "compute_capability": inventory.compute_capability,
        "driver": inventory.driver,
        "toolkit": inventory.toolkit,
        "cuda_compiler": inventory.cuda_compiler,
        "compiler": inventory.compiler,
        "rust": inventory.rust,
        "nix": inventory.nix_version,
        "cargo": inventory.cargo_version,
        "host_metadata_success_predicate": host_metadata_valid,
        "host_inventory": _host_inventory_record(inventory),
        "feature_enabled_build_import": {
            "command": shlex.join(build_command),
            "exit_status": build.exit_status,
            "verbatim_output": build.output,
        },
        "cuda_doctor": {
            "exit_status": 0 if build.exit_status == 0 else None,
            "diagnostic": diagnostic.as_json(),
        },
        "cuda_parity_evidence": {"exit_status": parity_exit, "record": parity_record},
        "probe_records": probe_records,
        "canonical_python_quri_tests": {
            "command": shlex.join(["nix", "develop", "--command", *canonical_test_command]),
            "exit_status": (
                canonical_tests.exit_status if diagnostic.available and inventory_valid else None
            ),
            "verbatim_output": canonical_tests.output,
        },
        "python_smoke": smoke.record,
        "error_probe_records": [error.record for error in errors],
    }
    return EvidenceResult(record, 0 if passed else 1)


def _host_evidence() -> int:
    result = _host_evidence_result()
    rendered = render_json(result.record)
    print(rendered)
    if configured_output := os.getenv("CUDA_WORKFLOW_RESULT"):
        Path(configured_output).write_text(rendered + "\n", encoding="utf-8")
    if github_output := os.getenv("GITHUB_OUTPUT"):
        status = "available" if result.record["result"] == "passed" else "unknown"
        if (
            result.record["diagnostic_status"]
            in {
                "forced_unavailable",
                "feature_disabled",
                "unsupported_target_os",
                "runtime_unavailable",
            }
            and status != "available"
        ):
            status = "unavailable"
        with Path(github_output).open("a", encoding="utf-8") as output:
            output.write(f"status={status}\n")
    return result.exit_status


def build_parser() -> argparse.ArgumentParser:
    """Create the diagnostics command-line parser."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in (
        "cuda-doctor",
        "test-cuda-runtime",
        "cuda-parity-evidence",
        "cuda-python-smoke",
        "cuda-host-evidence",
    ):
        command = subparsers.add_parser(name)
        if name == "cuda-doctor":
            command.add_argument("--format", choices=("human", "json"), default="human")
    subparsers.add_parser("test-metal")
    probe = subparsers.add_parser("cuda-probe")
    probe.add_argument("--probe-id", required=True)
    error = subparsers.add_parser("cuda-error-probe")
    error.add_argument("--probe-id", required=True)
    metal_record = subparsers.add_parser("metal-evidence-record")
    metal_record.add_argument("--workflow-result", type=Path, required=True)
    metal_record.add_argument("--output", type=Path, required=True)
    return parser


def _ci_outcome_exit_status(name: str) -> int | None:
    value = os.getenv(name)
    if value == "success":
        return 0
    if value in {"failure", "cancelled"}:
        return 1
    return None


def _metal_evidence(workflow_path: Path, output_path: Path) -> int:
    try:
        workflow = MetalWorkflowResult.from_json(
            json.loads(workflow_path.read_text(encoding="utf-8"))
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return 2
    fields: dict[str, Any] = {
        "schema_version": "qulomb.metal_host_evidence.v1",
        "record_kind": "metal_host_evidence",
        "backend": "metal",
        "target_sha": os.getenv("VALIDATION_TARGET_SHA", "null"),
        "run_id": os.getenv("VALIDATION_RUN_ID", "null"),
        "run_attempt": int(os.getenv("VALIDATION_RUN_ATTEMPT", "0")),
        "artifact_name": os.getenv("VALIDATION_ARTIFACT_NAME", "null"),
        "metal_build_exit_status": workflow.build.exit_status,
        "metal_doctor_exit_status": workflow.doctor.exit_status,
        "metal_doctor_status": workflow.doctor_status,
        "python_metal_tests_exit_status": workflow.python_tests.exit_status,
        "rust_metal_tests_exit_status": workflow.rust_tests.exit_status,
    }
    fields["metal_large_state_exit_status"] = _ci_outcome_exit_status("METAL_LARGE_STATE_OUTCOME")
    fields["metal_test_exit_status"] = _ci_outcome_exit_status("METAL_TESTS_OUTCOME")
    passed = (
        all(
            fields[key] == 0
            for key in (
                "metal_build_exit_status",
                "metal_doctor_exit_status",
                "python_metal_tests_exit_status",
                "rust_metal_tests_exit_status",
            )
        )
        and fields["metal_doctor_status"] == "available"
        and fields["metal_large_state_exit_status"] == 0
        and fields["metal_test_exit_status"] == 0
    )
    fields["status"] = (
        "available"
        if passed
        else "unavailable"
        if fields["metal_doctor_status"]
        in {
            "forced_unavailable",
            "feature_disabled",
            "unsupported_target_os",
            "runtime_unavailable",
        }
        else "failed"
    )
    fields["result"] = "passed" if passed else "failed"
    output_path.write_text(render_json(fields) + "\n", encoding="utf-8")
    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a", encoding="utf-8") as output:
            output.write(f"status={fields['status']}\n")
            output.write(f"target_sha={fields['target_sha']}\n")
            output.write(f"run_id={fields['run_id']}\n")
            output.write(f"run_attempt={fields['run_attempt']}\n")
    return (
        0
        if all(
            fields[key] is not None
            for key in (
                "metal_build_exit_status",
                "metal_doctor_exit_status",
                "python_metal_tests_exit_status",
                "rust_metal_tests_exit_status",
            )
        )
        else 1
    )


def main() -> int:
    """Dispatch one canonical diagnostics command."""
    args = build_parser().parse_args()
    if args.command == "test-metal":
        return test_metal()
    if args.command == "metal-evidence-record":
        return _metal_evidence(args.workflow_result, args.output)
    if args.command == "cuda-error-probe":
        return _error_probe(args.probe_id)
    if args.command == "cuda-host-evidence":
        return _host_evidence()
    diagnostic = probe_cuda()
    if args.command == "cuda-doctor":
        _print_cuda(diagnostic, args.format)
        return 0
    if args.command == "test-cuda-runtime":
        _print_cuda(diagnostic, "human")
        print(f"cuda_doctor_exit_status: 0\ncuda_doctor_status: {diagnostic.status}")
        return 0 if diagnostic.available else 1
    if args.command == "cuda-probe":
        record = _probe_record(args.probe_id, diagnostic)
        print(render_json(record))
        return int(record["exit_status"])
    if args.command == "cuda-parity-evidence":
        record, code = parity_evidence(diagnostic)
        print(render_json(record))
        return code
    if args.command == "cuda-python-smoke":
        return _python_smoke(diagnostic)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
