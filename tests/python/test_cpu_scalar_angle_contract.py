import platform
import sys

import numpy as np
import pytest
from qulomb import CircuitBuilder, InvalidCircuitError, Simulator, UnsupportedCapabilityError


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_public_initial_norm_violations_precede_precision(precision: str) -> None:
    circuit = CircuitBuilder(1).rx(0, 0.1).build()
    simulator = Simulator("cpu", precision)
    for values, diagnostic in [
        ([2.0**512, 0.0], "initial_state must be normalized"),
        ([2.0**512, np.nan], "initial_state values must be finite"),
    ]:
        with pytest.raises(InvalidCircuitError, match=diagnostic) as caught:
            simulator.run(circuit, np.array(values, dtype=np.complex128))
        assert (caught.value.error_code, caught.value.category) == ("invalid_input", "invalid")

    if precision == "f32":
        with pytest.raises(UnsupportedCapabilityError, match="dtype must match precision"):
            simulator.run(circuit, np.array([1.0, 0.0], dtype=np.complex128))


@pytest.mark.parametrize("axis", ["rx", "ry", "rz"])
def test_rotation_public_angle_rejected_before_target_and_not_appended(axis: str) -> None:
    builder = CircuitBuilder(1)
    with pytest.raises(InvalidCircuitError, match=f"{axis} angle must be a finite real number"):
        getattr(builder, axis)(1, float("nan"))
    np.testing.assert_array_equal(
        Simulator("cpu", "f64").run(builder.build()).to_numpy(),
        np.array([1, 0], dtype=np.complex128),
    )


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64" or platform.libc_ver()[0] != "glibc",
    reason="this finite tiny-sine public witness is scoped to the glibc x86-64 libm",
)
@pytest.mark.parametrize("axis", ["rx", "ry", "rz"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_rotation_public_coefficients_after_subnormal_f64_half(axis: str, precision: str) -> None:
    # Binary64 RNE: the half of 3u is 2u; the half of u is zero. The
    # isolated Rust test checks the multiplication separately from libm.
    u = float.fromhex("0x0.0000000000001p-1022")
    simulator = Simulator("cpu", precision)
    for angle, rounded in [(3 * u, 2 * u), (-3 * u, -2 * u), (u, 0.0), (-u, 0.0)]:
        coefficient = rounded if precision == "f64" else 0.0
        dtype = np.complex128 if precision == "f64" else np.complex64
        expected = np.array(
            {
                "rx": [1.0, -1j * coefficient],
                "ry": [1.0, coefficient],
                "rz": [1.0 - 1j * coefficient, 0.0],
            }[axis],
            dtype=dtype,
        )
        builder = CircuitBuilder(1)
        circuit = getattr(builder, axis)(0, angle).build()
        for run in (simulator.run, simulator._run_unfused):
            np.testing.assert_array_equal(run(circuit).to_numpy(), expected, strict=True)
