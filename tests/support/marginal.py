"""Shared marginal probability checks for prepared states."""

import numpy as np
from qulomb import CircuitBuilder, Simulator


def assert_marginal_preserves_small_weights(device: str, precision: str) -> None:
    """Check both orders of a large weight and weights below half an f32 ulp at 0.75."""
    simulator = Simulator(device, precision)
    circuit = CircuitBuilder(18).build()
    dtype, tol = (np.complex64, 1e-5) if precision == "f32" else (np.complex128, 1e-12)
    vector = np.zeros(1 << 18, dtype=dtype)
    even = 0.75 + ((1 << 17) - 1) * 2**-26
    vector[1] = 1j * np.sqrt(1 - even)
    for large_index in (-2, 0):
        vector[::2] = 2**-13
        vector[large_index] = 1j * np.sqrt(0.75)
        with simulator._prepare_state(circuit, vector) as state:
            actual = state._marginal_probabilities((0,))[0]
            np.testing.assert_allclose(
                actual, (even, 1 - even), atol=tol, rtol=0, err_msg=f"{large_index=}"
            )
