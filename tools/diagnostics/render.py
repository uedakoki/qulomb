"""Deterministic human and JSON renderers for typed diagnostics."""

from __future__ import annotations

import json
from typing import Any

from .models import CudaDiagnostic


def render_cuda_human(result: CudaDiagnostic) -> str:
    """Render the established CUDA doctor key/value output."""
    lines = list(result.raw_output)
    fields = (
        ("cuda_driver_library", result.cuda_driver_library or "missing"),
        ("cuda_ptxjit_library", result.cuda_ptxjit_library or "missing"),
        ("cuda_nvrtc_library", result.cuda_nvrtc_library or "missing"),
        ("cuda_nvrtc_builtins_library", result.cuda_nvrtc_builtins_library or "missing"),
        ("h_probe_result", result.h_probe_result),
        ("cnot_probe_result", result.cnot_probe_result),
        ("cuda_probe_error_code", result.cuda_probe_error_code),
        ("cuda_probe_error_stage", result.cuda_probe_error_stage),
        ("cuda_parity_suite_result", result.cuda_parity_suite_result),
    )
    lines.extend(f"{key}: {value}" for key, value in fields if value is not None)
    lines.extend(f"{key}: {value}" for key, value in result.observed.items())
    lines.append(f"status: {result.status}")
    return "\n".join(lines)


def render_json(value: dict[str, Any]) -> str:
    """Render stable JSON for CI and tests."""
    return json.dumps(value, indent=2, sort_keys=True)
