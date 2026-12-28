"""Compare every public builder gate with independent statevector actions."""

import numpy as np
import pytest
from qulomb import CircuitBuilder, InvalidCircuitError, Simulator

from tests.support.qulomb_reference import Circuit as ReferenceCircuit
from tests.support.qulomb_reference import Simulator as ReferenceSimulator

GATES = {
    **{
        name: (2,)
        for name in [
            "x",
            "y",
            "z",
            "h",
            "s",
            "sdag",
            "t",
            "tdag",
            "sqrtx",
            "sqrtxdag",
            "sqrty",
            "sqrtydag",
        ]
    },
    **{name: (0, -0.37) for name in ("rx", "ry", "rz", "u1")},
    "u2": (0, 0.27, -0.49),
    "u3": (0, -0.31, 0.27, -0.49),
    "cnot": (2, 0),
    "cz": (1, 2),
    "swap": (1, 0),
    "toffoli": (2, 0, 1),
    "global_phase": (0.55,),
    "pauli": ((2, 0), ("Y", "X")),
    "pauli_rotation": ((2, 0), ("Y", "Z"), -0.23),
    "unitary_matrix": ((2, 0), np.eye(4, dtype=np.complex128)[[1, 2, 3, 0]]),
}


@pytest.mark.parametrize("name", GATES)
@pytest.mark.parametrize(
    ("precision", "dtype", "tol"), [("f32", np.complex64, 1e-6), ("f64", np.complex128, 1e-13)]
)
def test_builder_plan_and_snapshot(name, precision, dtype, tol):
    values = np.arange(1, 9)
    initial = (values + 1j * values[::-1]).astype(dtype)
    initial /= np.linalg.norm(initial)
    builder = CircuitBuilder(3).h(0)
    assert getattr(builder, name)(*GATES[name]) is builder
    snapshot = builder.build()
    with pytest.raises(InvalidCircuitError):
        builder.cnot(0, 0)
    after_rejection = builder.build()
    builder.x(1)

    reference = getattr(ReferenceCircuit(3).h(0), name)(*GATES[name])
    expected = ReferenceSimulator(precision).run(reference, initial)
    simulator = Simulator(device="cpu", precision=precision)
    for circuit in (snapshot, after_rejection):
        for run in (simulator.run, simulator._run_unfused):
            np.testing.assert_allclose(run(circuit, initial).to_numpy(), expected, rtol=0, atol=tol)
