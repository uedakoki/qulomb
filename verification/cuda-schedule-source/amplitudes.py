"""Independent analytic fixture; CPU by default, explicit CUDA only if selected."""

import argparse

import numpy as np
from qulomb import Circuit, CircuitBuilder, Simulator


def circuit() -> Circuit:
    """Two separately uploaded f32 matrices and intervening in-place actions."""
    u = np.zeros((4, 4), dtype=np.complex64)
    v = np.zeros_like(u)
    for column in range(4):
        a, b = column & 1, column >> 1
        u[(a ^ b) + 2 * b, column] = 1j if b else 1
        v[b + 2 * a, column] = -1 if b else 1
    builder = CircuitBuilder(3).h(0).rx(0, np.pi / 2).cnot(0, 1)
    builder.unitary_matrix((2, 0), u).x(2).unitary_matrix((2, 0), v).z(1).h(2).x(2)
    return builder.build()


def main() -> None:
    """Compare both routes to the same source-order expression, not to each other."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    expected = np.zeros(8, dtype=np.complex128)
    # 0+3 -> 0+i7 -> 4+i3 -> 1-i6 -> 1+i6, times exp(-iπ/4)/sqrt(2).
    expected[[1, 2, 5, 6]] = np.exp(-1j * np.pi / 4) / 2 * np.array([1, -1j, 1, 1j])
    sim = Simulator(device=args.device, precision="f32")
    gates = circuit()
    for label, run in (("fused", sim.run), ("direct", sim._run_unfused)):
        actual = run(gates).to_numpy()
        if actual.dtype != np.complex64:
            raise AssertionError(f"expected complex64, got {actual.dtype}")
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
        print(f"{args.device}/{label} independent amplitudes: {actual.tolist()}")


if __name__ == "__main__":
    main()
