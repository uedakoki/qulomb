"""Internal diagnostics for Metal build and runtime availability."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from . import _native
from .circuit import CircuitBuilder
from .simulator import Simulator

_F32_RTOL = 1e-5
_F32_ATOL = 1e-6


@dataclass(frozen=True)
class MetalDiagnostic:
    """Structured result for the current Metal availability probe."""

    status: str
    available: bool
    forced_unavailable: bool
    metal_feature_enabled: bool
    native_target_os: str
    error: str | None
    recommendation: str


def _metal_feature_enabled() -> bool:
    return bool(_native.metal_feature_enabled())


def _native_target_os() -> str:
    return str(_native.native_target_os())


def probe_metal() -> MetalDiagnostic:
    """Return a diagnostic that distinguishes forced, build, and runtime unavailability."""
    forced_unavailable = os.environ.get("QULOMB_FORCE_METAL_UNAVAILABLE") == "1"
    feature_enabled = _metal_feature_enabled()
    target_os = _native_target_os()

    if forced_unavailable:
        return MetalDiagnostic(
            status="forced_unavailable",
            available=False,
            forced_unavailable=True,
            metal_feature_enabled=feature_enabled,
            native_target_os=target_os,
            error=None,
            recommendation=(
                "Unset QULOMB_FORCE_METAL_UNAVAILABLE=1 before treating Metal as unavailable."
            ),
        )

    if not feature_enabled:
        return MetalDiagnostic(
            status="feature_disabled",
            available=False,
            forced_unavailable=False,
            metal_feature_enabled=False,
            native_target_os=target_os,
            error=None,
            recommendation=(
                "Reinstall qulomb with "
                "`--reinstall-package qulomb --config-setting=build-args=--features=metal`, "
                "or run `just test-metal`."
            ),
        )

    if target_os != "macos":
        return MetalDiagnostic(
            status="unsupported_target_os",
            available=False,
            forced_unavailable=False,
            metal_feature_enabled=True,
            native_target_os=target_os,
            error=None,
            recommendation="Metal is only available for Qulomb on macOS targets.",
        )

    try:
        amplitudes = Simulator(device="metal").run(CircuitBuilder(1).h(0).build()).to_numpy()
    # A diagnostic must preserve every ordinary operation failure instead of crashing.
    except Exception as exc:  # noqa: BLE001
        return MetalDiagnostic(
            status="runtime_unavailable",
            available=False,
            forced_unavailable=False,
            metal_feature_enabled=True,
            native_target_os=target_os,
            error=f"{type(exc).__name__}: {exc}",
            recommendation="Check the local Metal runtime/device and run `just test-metal` again.",
        )

    if amplitudes.shape != (2,):
        return MetalDiagnostic(
            status="runtime_probe_failed",
            available=False,
            forced_unavailable=False,
            metal_feature_enabled=True,
            native_target_os=target_os,
            error=f"Metal probe returned shape {amplitudes.shape}; expected (2,).",
            recommendation=(
                "The Metal probe returned an invalid result; rerun `just metal-doctor` "
                "and `just test-metal`."
            ),
        )

    if amplitudes.dtype != np.dtype(np.complex64):
        return MetalDiagnostic(
            status="runtime_probe_failed",
            available=False,
            forced_unavailable=False,
            metal_feature_enabled=True,
            native_target_os=target_os,
            error=f"Metal probe returned dtype {amplitudes.dtype}; expected complex64.",
            recommendation=(
                "The Metal probe returned an invalid result; rerun `just metal-doctor` "
                "and `just test-metal`."
            ),
        )

    if not np.all(np.isfinite(amplitudes)):
        return MetalDiagnostic(
            status="runtime_probe_failed",
            available=False,
            forced_unavailable=False,
            metal_feature_enabled=True,
            native_target_os=target_os,
            error="Metal probe returned non-finite amplitudes.",
            recommendation=(
                "The Metal probe returned an invalid result; rerun `just metal-doctor` "
                "and `just test-metal`."
            ),
        )

    expected = np.full(2, 1.0 / np.sqrt(2.0), dtype=np.complex64)
    if not np.allclose(amplitudes, expected, rtol=_F32_RTOL, atol=_F32_ATOL):
        return MetalDiagnostic(
            status="runtime_probe_failed",
            available=False,
            forced_unavailable=False,
            metal_feature_enabled=True,
            native_target_os=target_os,
            error="Metal probe result did not match the expected H statevector.",
            recommendation=(
                "The Metal probe returned an invalid result; rerun `just metal-doctor` "
                "and `just test-metal`."
            ),
        )

    return MetalDiagnostic(
        status="available",
        available=True,
        forced_unavailable=False,
        metal_feature_enabled=True,
        native_target_os=target_os,
        error=None,
        recommendation=(
            "Metal is available: the 1-qubit H circuit executed and read back correctly."
        ),
    )


def format_metal_diagnostic(result: MetalDiagnostic) -> str:
    """Format a Metal diagnostic for terminal output."""
    lines = [
        "Qulomb Metal diagnostic",
        f"status: {result.status}",
        f"available: {str(result.available).lower()}",
        f"forced_unavailable: {str(result.forced_unavailable).lower()}",
        f"metal_feature_enabled: {str(result.metal_feature_enabled).lower()}",
        f"native_target_os: {result.native_target_os}",
    ]
    if result.error is not None:
        lines.append(f"error: {result.error}")
    lines.append(f"recommendation: {result.recommendation}")
    return "\n".join(lines)


def main() -> None:
    """Print Metal availability diagnostics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=("human", "json"), default="human")
    args = parser.parse_args()
    result = probe_metal()
    if args.format == "json":
        print(json.dumps(asdict(result), sort_keys=True))
    else:
        print(format_metal_diagnostic(result))


if __name__ == "__main__":
    main()
