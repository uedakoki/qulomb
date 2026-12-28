"""Public native CPU check for two kinds of ordered diagonal runs and a barrier."""

import numpy as np
from qulomb import CircuitBuilder, Simulator

targets = (3, 0)
phases = np.asarray((1, 1j, -1, -1j))
controls = (3, 2)
local = np.diag([1j, -1j])
circuit = (
    CircuitBuilder(4)
    .s(1)
    .unitary_matrix(targets, np.diag(phases))
    .cnot(3, 2)
    .pauli([3, 1], ["Z", "Z"])
    ._multi_controlled(controls, 1, local)
    .cz(0, 2)
    .build()
)
initial = np.array([1j ** (i // 3 % 4) / 4 for i in range(16)])


def _oracle(*, reversed_order: bool = False, skip_controls: bool = False) -> np.ndarray:
    output = np.zeros(16, dtype=np.complex128)
    for basis, value in enumerate(initial):
        q = [basis // 2**j % 2 for j in range(4)]
        a, b = (0, 3) if reversed_order else targets
        value *= 1j ** q[1] * phases[q[a] + 2 * q[b]]
        # Propagate computational labels through the independent CNOT basis map.
        q[2] = (q[2] + q[3]) % 2
        value *= (-1) ** (q[3] + q[1]) * (-1) ** (q[0] * q[2])
        if all(q[k] for k in controls) or skip_controls:
            value *= 1j * (-1) ** q[1]
        output[sum(bit * 2**i for i, bit in enumerate(q))] = value
    return output


expected = _oracle()
for precision, ty in [("f32", np.complex64), ("f64", np.complex128)]:
    sim = Simulator(device="cpu", precision=precision)
    for run in [sim.run, sim._run_unfused]:
        np.testing.assert_array_equal(
            run(circuit, initial_state=initial.astype(ty)).to_numpy(), expected
        )
    print(f"{precision}: optimized and unfused exact, all {expected.size} amplitudes")

for name in ["reversed_order", "skip_controls"]:
    different = np.count_nonzero(_oracle(**{name: True}) != expected)
    if not different:
        raise ValueError(f"{name} did not change the independent state")
    print(f"{name}: {different} discrepant amplitudes")
