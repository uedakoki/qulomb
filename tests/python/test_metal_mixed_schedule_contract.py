"""An independent raw-state witness across Metal fused and generic scratch."""

import math

import numpy as np
import pytest
from qulomb import CircuitBuilder, Simulator


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("metal", marks=pytest.mark.requires_metal)],
)
def test_mixed_schedule_preserves_both_planes(device: str) -> None:
    circuit = CircuitBuilder(6).x(0).x(1).h(2).x(3).x(4).x(5).s(2)
    # A two-target iSWAP would use Metal's in-place quartet kernel. Embed
    # the same operation with identity on q3 to exercise generic scratch.
    iswap = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=np.complex64)
    circuit.unitary_matrix([4, 2, 3], np.kron(np.eye(2, dtype=np.complex64), iswap)).s(4).z(0).x(
        0
    ).x(1).x(3).x(4).y(5)
    built = circuit.build()
    expected = np.zeros(64, dtype=np.complex128)
    # Before the matrix, 59 carries 1 and 63 carries i. iSWAP sends the
    # first to 47 with i, leaving 63 with i. S4 then Z0 give -i and 1.
    # X0/X1/X3/X4 and Y5 XOR both indices with 59. q5 is 1 in
    # both branches, so its Y also multiplies both amplitudes by -i.
    magnitude = 1 / math.sqrt(2)
    expected[20] = -magnitude
    expected[4] = -1j * magnitude

    simulator = Simulator(device=device, precision="f32")
    for run in (simulator.run, simulator._run_unfused):
        value = run(built).to_numpy()
        assert value.dtype == np.complex64
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-6)
