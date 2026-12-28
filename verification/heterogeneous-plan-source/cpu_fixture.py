"""Compare both compiled CPU planner paths to an independent high-precision circuit."""

from collections.abc import Sequence

import mpmath as mp
import numpy as np
from numpy.typing import NDArray
from qulomb import (
    Circuit,
    CircuitBuilder,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)

type Gate = tuple[str, tuple[int, ...], str | None]
N = 4
GATES: tuple[Gate, ...] = (
    ("rz", (0,), "0.369"),
    ("cz", (0, 2), None),
    ("h", (0,), None),
    ("ry", (2,), "-0.27"),
    ("rx", (0,), "0.73"),
    ("cnot", (0, 3), None),
    ("u1", (3,), "0.24"),
    ("cz", (2, 3), None),
    ("h", (3,), None),
    ("s", (3,), None),
)


def product(gates: Sequence[Gate], initial: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Apply independent little-endian dense basis operators, rounding only the final result."""
    with mp.workdps(80):
        state = [mp.mpc(v.real, v.imag) for v in initial]
        for name, qs, angle in gates:
            quantum = qs[0]
            if name == "cnot":
                state = [
                    state[i ^ (1 << qs[1])] if (i >> quantum) & 1 else state[i]
                    for i in range(len(state))
                ]
                continue
            if name == "cz":
                state = [
                    -v if ((i >> qs[1]) & 1) and ((i >> quantum) & 1) else v
                    for i, v in enumerate(state)
                ]
                continue
            # Use reconstructed exact binary input (the submitted Python float),
            # not the decimal spelling of a parameter after rounding.
            t = mp.mpf(float(angle)) if angle is not None else mp.mpf(0)
            sine, cosine = mp.sin(t / 2), mp.cos(t / 2)
            r = 1 / mp.sqrt(2)
            mat = {
                "rz": ((mp.exp(-1j * t / 2), 0), (0, mp.exp(1j * t / 2))),
                "rx": ((cosine, -1j * sine), (-1j * sine, cosine)),
                "ry": ((cosine, -sine), (sine, cosine)),
                "u1": ((1, 0), (0, mp.exp(1j * t))),
                "h": ((r, r), (r, -r)),
                "s": ((1, 0), (0, 1j)),
            }[name]
            updated = []
            for i in range(len(state)):
                bits = format(i, f"0{N}b")
                position = len(bits) - 1 - quantum
                a = int(bits[:position] + "0" + bits[position + 1 :], 2)
                b = int(bits[:position] + "1" + bits[position + 1 :], 2)
                row = mat[int(bits[position])]
                updated.append(row[0] * state[a] + row[1] * state[b])
            state = updated
        return np.array([complex(value) for value in state])


def build(gates: Sequence[Gate], *, measurement: bool = False) -> Circuit:
    """Append the same supported named families through the actual Python API."""
    builder = CircuitBuilder(N, n_clbits=int(measurement))
    for name, qs, angle in gates:
        method = getattr(builder, name)
        if angle is None:
            method(*qs)
        else:
            method(*qs, float(angle))
    if measurement:
        builder.measure([0], [0])
    return builder.build()


def _test_error_precedence(
    simulator: Simulator, initial: NDArray[np.complex128], dtype: type[np.complexfloating]
) -> None:
    circuit = build(GATES, measurement=True)
    wrong_dtype = np.complex128 if dtype == np.complex64 else np.complex64
    cases = (
        (np.full(1 << N, np.nan, dtype=wrong_dtype), InvalidCircuitError, "values must be finite"),
        (np.zeros(1 << N, dtype=wrong_dtype), InvalidCircuitError, "must be normalized"),
        (initial.astype(wrong_dtype), UnsupportedCapabilityError, "dtype must match precision"),
        (initial.astype(dtype), UnsupportedCapabilityError, "measurement requires run_shots"),
    )
    for run in (simulator.run, simulator._run_unfused):
        for source, kind, message in cases:
            try:
                run(circuit, initial_state=source)
            except kind as exc:
                if message not in str(exc):
                    raise AssertionError(f"incorrect first public error: {exc}") from exc
            else:
                raise AssertionError(f"public route unexpectedly accepted {message}")


def main() -> None:
    """Check state outputs and earlier typed errors, without constructing a device."""
    phases = np.array([1, 1j, -1, -1j], dtype=np.complex128)
    prepared = phases[[((i * 7) ^ (i // 3)) % 4 for i in range(1 << N)]] / 4
    circuit = build(GATES)
    exact = product(GATES, prepared)
    for precision, dtype, envelope in (
        ("f32", np.complex64, 5e-6),
        ("f64", np.complex128, 3e-14),
    ):
        simulator = Simulator(device="cpu", precision=precision)
        for label, run in (("on", simulator.run), ("off", simulator._run_unfused)):
            actual = run(circuit, initial_state=prepared.astype(dtype)).to_numpy()
            np.testing.assert_allclose(actual, exact, rtol=0, atol=envelope)
            max_error = np.max(np.abs(actual - exact))
            print(f"{precision} optimization={label}: max complex error={max_error:.3g}")
        _test_error_precedence(simulator, prepared, dtype)
        # The computational-basis input |01⟩ takes S phase +i, then SWAP
        # moves that amplitude (not its conjugate) to |10⟩.
        permuted = CircuitBuilder(2).s(0).swap(0, 1).build()
        for run in (simulator.run, simulator._run_unfused):
            for sign in (1, -1, 1):
                source = np.array([0, sign, 0, 0], dtype=dtype)
                raw = run(permuted, initial_state=source).to_numpy()
                np.testing.assert_array_equal(
                    raw, np.array([0, 0, sign * 1j, 0], dtype=dtype), strict=True
                )
                np.testing.assert_array_equal(source, np.array([0, sign, 0, 0], dtype=dtype))
        print(f"{precision} raw S/SWAP A→B→A, both plans and raw dtype passed")
    for bad, changed in (
        ("skip CNOT after fused run", (*GATES[:5], *GATES[6:])),
        ("reverse repeated-target fusion", (*GATES[:2], GATES[4], GATES[3], GATES[2], *GATES[5:])),
        ("diagonal phase crosses H", (*GATES[:8], GATES[9], GATES[8])),
    ):
        diff = np.max(np.abs(product(changed, prepared) - exact))
        if not diff > 5e-6:
            raise AssertionError(f"negative witness escaped: {bad}")
        print(f"{bad}: max complex discrepancy={diff:.3g}")


if __name__ == "__main__":
    main()
