"""Small native density capture driver; do not use CPU as the expected oracle."""

import sys

import numpy as np
from qulomb import CircuitBuilder, Simulator


def main(device: str) -> None:
    """Check exact dyadic observables of both signs and both target orders."""
    if device not in {"cpu", "metal", "cuda"}:
        raise ValueError(f"explicit native device required: {device}")
    for phase in (1, -1):
        operator = np.array([[0, 1], [phase * 1j, 0]], dtype=np.complex128)
        result = Simulator._run_density_matrix(
            CircuitBuilder(1).build(),
            device=device,
            precision="f32",
            initial_state=np.array([0.5 + 0.5j, 0.5 + 0.5j], dtype=np.complex64),
            channel_applications=((0, (0,), operator[None, ...]),),
            probabilities=True,
            pauli_terms=((("Y", 0),),),
        )
        np.testing.assert_array_equal(result[0], [0.5, 0.5])
        np.testing.assert_array_equal((*result[1], result[2]), [float(phase), 1.0])
        print(device, "1q phase", phase, "=>", result)

        # (I/2,I/2,I/2,V/2) with V: 0→0, 1→3, 2→2, 3→1, and a
        # relative phase i or -i on columns 1 and 3. The input is |01>+|11>.
        operators = np.repeat((np.eye(4, dtype=np.complex128) / 2)[None, ...], 4, axis=0)
        operators[3] = 0
        operators[3, [0, 3, 2, 1], [0, 1, 2, 3]] = [0.5, phase * 0.5j, 0.5, phase * 0.5j]
        for targets, diagonal, xy in (
            ((1, 0), [0.0, 0.5, 0.125, 0.375], phase * 0.25),
            ((0, 1), [0.0, 0.5, 0.0, 0.5], 0.0),
        ):
            result = Simulator._run_density_matrix(
                CircuitBuilder(2).build(),
                device=device,
                precision="f32",
                initial_state=np.array([0, 0.5 + 0.5j, 0, 0.5 + 0.5j], dtype=np.complex64),
                channel_applications=((0, targets, operators),),
                probabilities=True,
                pauli_terms=((("X", 0), ("Y", 1)),),
            )
            np.testing.assert_array_equal(result[0], diagonal)
            np.testing.assert_array_equal((*result[1], result[2]), [xy, 1.0])
            print(device, "2q phase", phase, "targets", targets, "=>", result)


if __name__ == "__main__":
    main(sys.argv[1])
