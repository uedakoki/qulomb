from __future__ import annotations

import numpy as np
import pytest
from qulomb import Circuit, DeviceUnavailableError


def _enable_metal_probe(monkeypatch: pytest.MonkeyPatch, diagnostics: object) -> None:
    monkeypatch.delenv("QULOMB_FORCE_METAL_UNAVAILABLE", raising=False)
    monkeypatch.setattr(diagnostics, "_metal_feature_enabled", lambda: True)
    monkeypatch.setattr(diagnostics, "_native_target_os", lambda: "macos")


def test_metal_diagnostic_reports_forced_unavailable_before_build_state(monkeypatch) -> None:
    import qulomb._metal_diagnostics as diagnostics

    monkeypatch.setenv("QULOMB_FORCE_METAL_UNAVAILABLE", "1")
    monkeypatch.setattr(diagnostics, "_metal_feature_enabled", lambda: False)

    result = diagnostics.probe_metal()

    assert result.available is False
    assert result.status == "forced_unavailable"
    assert result.forced_unavailable is True
    assert "QULOMB_FORCE_METAL_UNAVAILABLE=1" in result.recommendation


def test_metal_diagnostic_distinguishes_feature_disabled(monkeypatch) -> None:
    import qulomb._metal_diagnostics as diagnostics

    monkeypatch.delenv("QULOMB_FORCE_METAL_UNAVAILABLE", raising=False)
    monkeypatch.setattr(diagnostics, "_metal_feature_enabled", lambda: False)
    monkeypatch.setattr(diagnostics, "_native_target_os", lambda: "macos")

    result = diagnostics.probe_metal()

    assert result.available is False
    assert result.status == "feature_disabled"
    assert result.metal_feature_enabled is False
    assert "--features=metal" in result.recommendation


def test_metal_diagnostic_reports_unsupported_target_before_runtime_probe(monkeypatch) -> None:
    import qulomb._metal_diagnostics as diagnostics

    class UnexpectedSimulator:
        def __init__(self, device: str) -> None:
            pytest.fail(f"runtime probe must not run for {device=}")

    monkeypatch.delenv("QULOMB_FORCE_METAL_UNAVAILABLE", raising=False)
    monkeypatch.setattr(diagnostics, "_metal_feature_enabled", lambda: True)
    monkeypatch.setattr(diagnostics, "_native_target_os", lambda: "linux")
    monkeypatch.setattr(diagnostics, "Simulator", UnexpectedSimulator)

    result = diagnostics.probe_metal()

    assert result.available is False
    assert result.status == "unsupported_target_os"


def test_metal_diagnostic_distinguishes_runtime_unavailable(monkeypatch) -> None:
    import qulomb._metal_diagnostics as diagnostics

    class UnavailableSimulator:
        def __init__(self, device: str) -> None:
            assert device == "metal"
            raise DeviceUnavailableError("device unavailable: metal")

    _enable_metal_probe(monkeypatch, diagnostics)
    monkeypatch.setattr(diagnostics, "Simulator", UnavailableSimulator)

    result = diagnostics.probe_metal()

    assert result.available is False
    assert result.status == "runtime_unavailable"
    assert result.error == "DeviceUnavailableError: device unavailable: metal"


@pytest.mark.parametrize("failure_stage", ["construction", "run", "readback"])
def test_metal_diagnostic_preserves_runtime_exception(monkeypatch, failure_stage: str) -> None:
    import qulomb._metal_diagnostics as diagnostics

    class FailingStateVector:
        def to_numpy(self) -> np.ndarray:
            if failure_stage == "readback":
                raise LookupError("readback exploded")
            return np.array([1.0, 0.0], dtype=np.complex64)

    class FailingSimulator:
        def __init__(self, device: str) -> None:
            assert device == "metal"
            if failure_stage == "construction":
                raise RuntimeError("construction exploded")

        def run(self, circuit: Circuit) -> FailingStateVector:
            assert isinstance(circuit, Circuit)
            if failure_stage == "run":
                raise ArithmeticError("run exploded")
            return FailingStateVector()

    _enable_metal_probe(monkeypatch, diagnostics)
    monkeypatch.setattr(diagnostics, "Simulator", FailingSimulator)

    result = diagnostics.probe_metal()

    expected_errors = {
        "construction": "RuntimeError: construction exploded",
        "run": "ArithmeticError: run exploded",
        "readback": "LookupError: readback exploded",
    }
    assert result.available is False
    assert result.status == "runtime_unavailable"
    assert result.error == expected_errors[failure_stage]


@pytest.mark.parametrize(
    ("amplitudes", "reason"),
    [
        (np.array([1.0], dtype=np.complex64), "shape"),
        (np.array([np.nan, 0.0], dtype=np.complex64), "non-finite"),
        (np.array([1.0, 0.0], dtype=np.complex64), "expected H statevector"),
    ],
)
def test_metal_diagnostic_rejects_invalid_probe_result(
    monkeypatch, amplitudes: np.ndarray, reason: str
) -> None:
    import qulomb._metal_diagnostics as diagnostics

    class ProbeStateVector:
        def to_numpy(self) -> np.ndarray:
            return amplitudes

    class ProbeSimulator:
        def __init__(self, device: str) -> None:
            assert device == "metal"

        def run(self, circuit: Circuit) -> ProbeStateVector:
            assert isinstance(circuit, Circuit)
            return ProbeStateVector()

    _enable_metal_probe(monkeypatch, diagnostics)
    monkeypatch.setattr(diagnostics, "Simulator", ProbeSimulator)

    result = diagnostics.probe_metal()

    assert result.available is False
    assert result.status == "runtime_probe_failed"
    assert result.error is not None
    assert reason in result.error
    assert "probe" in result.recommendation.lower()


@pytest.mark.parametrize(
    "amplitudes",
    [
        np.array([1.0 / np.sqrt(2.0)] * 2, dtype=np.float64),
        np.array(["0.70710677", "0.70710677"]),
    ],
)
def test_metal_diagnostic_rejects_non_complex64_probe_dtype(
    monkeypatch, amplitudes: np.ndarray
) -> None:
    import qulomb._metal_diagnostics as diagnostics

    class ProbeStateVector:
        def to_numpy(self) -> np.ndarray:
            return amplitudes

    class ProbeSimulator:
        def __init__(self, device: str) -> None:
            assert device == "metal"

        def run(self, circuit: Circuit) -> ProbeStateVector:
            assert isinstance(circuit, Circuit)
            return ProbeStateVector()

    _enable_metal_probe(monkeypatch, diagnostics)
    monkeypatch.setattr(diagnostics, "Simulator", ProbeSimulator)

    result = diagnostics.probe_metal()

    assert result.available is False
    assert result.status == "runtime_probe_failed"
    assert result.error == (f"Metal probe returned dtype {amplitudes.dtype}; expected complex64.")


def test_metal_diagnostic_runs_h_circuit_and_reports_available(monkeypatch) -> None:
    import qulomb._metal_diagnostics as diagnostics

    calls: list[str] = []

    class ProbeCircuit:
        pass

    class ProbeCircuitBuilder:
        def __init__(self, n_qubits: int) -> None:
            assert n_qubits == 1
            calls.append("builder")

        def h(self, target: int) -> ProbeCircuitBuilder:
            assert target == 0
            calls.append("h")
            return self

        def build(self) -> ProbeCircuit:
            calls.append("build")
            return ProbeCircuit()

    class AvailableStateVector:
        def to_numpy(self) -> np.ndarray:
            calls.append("readback")
            amplitude = np.float32(1.0 / np.sqrt(2.0))
            return np.array([amplitude, amplitude], dtype=np.complex64)

    class AvailableSimulator:
        def __init__(self, device: str) -> None:
            assert device == "metal"
            calls.append("construct")

        def run(self, circuit: object) -> AvailableStateVector:
            assert isinstance(circuit, ProbeCircuit)
            calls.append("run")
            return AvailableStateVector()

    _enable_metal_probe(monkeypatch, diagnostics)
    monkeypatch.setattr(diagnostics, "CircuitBuilder", ProbeCircuitBuilder)
    monkeypatch.setattr(diagnostics, "Simulator", AvailableSimulator)

    result = diagnostics.probe_metal()

    assert calls == ["construct", "builder", "h", "build", "run", "readback"]
    assert result.available is True
    assert result.status == "available"
    assert "H circuit" in result.recommendation


def test_metal_diagnostic_text_includes_reason_and_recommendation(monkeypatch) -> None:
    import qulomb._metal_diagnostics as diagnostics

    monkeypatch.delenv("QULOMB_FORCE_METAL_UNAVAILABLE", raising=False)
    monkeypatch.setattr(diagnostics, "_metal_feature_enabled", lambda: False)
    monkeypatch.setattr(diagnostics, "_native_target_os", lambda: "macos")

    text = diagnostics.format_metal_diagnostic(diagnostics.probe_metal())

    assert "status: feature_disabled" in text
    assert "metal_feature_enabled: false" in text
    assert "recommendation:" in text
