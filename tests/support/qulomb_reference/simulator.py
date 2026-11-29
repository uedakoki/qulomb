"""Test-support NumPy reference simulator used as the correctness oracle."""

from __future__ import annotations

import sys
from numbers import Integral
from operator import index as normalize_index
from typing import SupportsIndex, cast

import numpy as np

from .circuit import Circuit, Gate, MatrixPayload


class Simulator:
    """NumPy reference simulator used as the correctness oracle."""

    def __init__(self, precision: str = "f32") -> None:
        """Create a reference simulator for the requested precision."""
        if precision not in ("f32", "f64"):
            raise ValueError(f"unsupported precision: {precision}")
        self.precision = precision

    def run(self, circuit: Circuit, initial_state: object = None) -> np.ndarray:
        """Execute `circuit` and return its statevector."""
        state = self._prepare_initial_state(circuit, initial_state)
        for gate in circuit.gates:
            self._apply_gate(state, gate)
        return state

    def probabilities(self, state: np.ndarray) -> np.ndarray:
        """Return computational-basis probabilities for `state`."""
        self._validate_state_array(state)
        dtype = np.float32 if state.dtype == np.complex64 else np.float64
        return np.abs(state).astype(dtype) ** 2

    def run_shots(self, circuit: Circuit, shots: int, *, seed: int | None = None) -> dict[int, int]:
        """Execute independent shots with mid-circuit measurement collapse."""
        if not isinstance(circuit, Circuit):
            raise ValueError("circuit must be a Circuit")
        normalized_shots = self._normalize_run_integer(
            shots,
            field="shots",
            maximum=sys.maxsize,
        )
        normalized_seed = (
            None
            if seed is None
            else self._normalize_run_integer(
                seed,
                field="seed",
                maximum=(1 << 64) - 1,
            )
        )
        if normalized_shots == 0:
            return {}

        rng = np.random.default_rng(normalized_seed)
        counts: dict[int, int] = {}
        for _ in range(normalized_shots):
            state = self._prepare_initial_state(circuit, None)
            classical = 0
            for gate in circuit.gates:
                if gate.kind != "measurement":
                    self._apply_gate(state, gate)
                    continue
                probabilities = self._measurement_probabilities(state, gate.targets)
                outcome = self._sample_measurement_outcome(probabilities, rng)
                self._collapse_measurement(state, gate.targets, outcome)
                for bit, cbit in enumerate(gate.controls):
                    if (outcome >> bit) & 1:
                        classical |= 1 << cbit
                    else:
                        classical &= ~(1 << cbit)
            counts[classical] = counts.get(classical, 0) + 1
        return counts

    @staticmethod
    def _normalize_run_integer(value: object, *, field: str, maximum: int) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{field} must be a non-negative integer")
        try:
            normalized = normalize_index(cast(SupportsIndex, value))
        except Exception:  # noqa: BLE001 - hostile ``__index__`` implementations
            raise ValueError(f"{field} must be a non-negative integer") from None
        if normalized < 0 or normalized > maximum:
            raise ValueError(f"{field} out of range")
        return normalized

    @staticmethod
    def _measurement_outcome(basis_index: int, targets: tuple[int, ...]) -> int:
        outcome = 0
        for bit, target in enumerate(targets):
            outcome |= ((basis_index >> target) & 1) << bit
        return outcome

    def _measurement_probabilities(
        self,
        state: np.ndarray,
        targets: tuple[int, ...],
    ) -> np.ndarray:
        probabilities = np.zeros(1 << len(targets), dtype=np.float64)
        for basis_index, amplitude in enumerate(state):
            outcome = self._measurement_outcome(basis_index, targets)
            probabilities[outcome] += float(abs(amplitude) ** 2)
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
            raise RuntimeError("measurement probabilities are invalid")
        return probabilities

    @staticmethod
    def _sample_measurement_outcome(
        probabilities: np.ndarray,
        rng: np.random.Generator,
    ) -> int:
        total = float(np.sum(probabilities, dtype=np.float64))
        if not np.isfinite(total) or total <= 0.0:
            raise RuntimeError("measurement probability mass is not positive and finite")
        threshold = float(rng.random()) * total
        last_positive: int | None = None
        for outcome, probability in enumerate(probabilities):
            normalized_probability = float(probability)
            if normalized_probability > 0.0:
                last_positive = outcome
                if threshold < normalized_probability:
                    return outcome
            threshold -= normalized_probability
        if last_positive is None:
            raise RuntimeError("measurement distribution has no positive outcome")
        return last_positive

    def _collapse_measurement(
        self,
        state: np.ndarray,
        targets: tuple[int, ...],
        outcome: int,
    ) -> None:
        selected = np.fromiter(
            (
                self._measurement_outcome(basis_index, targets) == outcome
                for basis_index in range(len(state))
            ),
            dtype=np.bool_,
            count=len(state),
        )
        selected_norm = float(
            np.sum(np.abs(state[selected]).astype(np.float64) ** 2, dtype=np.float64)
        )
        if not np.isfinite(selected_norm) or selected_norm <= 0.0:
            raise RuntimeError("sampled measurement outcome has zero or invalid norm")
        state[~selected] = 0.0
        state[selected] /= np.sqrt(selected_norm)

    def norm(self, state: np.ndarray) -> float:
        """Return total probability mass for `state`."""
        self._validate_state_array(state)
        dtype = np.float32 if state.dtype == np.complex64 else np.float64
        return float(np.sum(self.probabilities(state), dtype=dtype))

    @staticmethod
    def _validate_state_array(state: object) -> None:
        if not isinstance(state, np.ndarray):
            raise ValueError("state must be a NumPy array")
        if state.ndim != 1:
            raise ValueError("state must be a one-dimensional statevector")
        if state.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise ValueError("state dtype must be complex64 or complex128")
        if not np.all(np.isfinite(state)):
            raise ValueError("state values must be finite")

    def _prepare_initial_state(self, circuit: Circuit, initial_state: object) -> np.ndarray:
        dtype = np.complex64 if self.precision == "f32" else np.complex128
        expected_len = 1 << circuit.n_qubits
        if initial_state is None:
            state = np.zeros(expected_len, dtype=dtype)
            state[0] = dtype(1.0 + 0.0j)
            return state
        if isinstance(initial_state, Integral) and not isinstance(initial_state, bool):
            try:
                basis_index = int(initial_state)
            except Exception:  # noqa: BLE001 - foreign Integral implementations may fail conversion
                raise ValueError("unsupported initial_state type") from None
            if basis_index < 0 or basis_index >= expected_len:
                raise ValueError("initial_state basis index out of range")
            state = np.zeros(expected_len, dtype=dtype)
            state[basis_index] = dtype(1.0 + 0.0j)
            return state
        if isinstance(initial_state, np.ndarray):
            if initial_state.ndim != 1 or initial_state.shape != (expected_len,):
                raise ValueError("initial_state shape must be (2**n,)")
            if initial_state.dtype != dtype:
                raise ValueError("initial_state dtype must match precision")
            if not np.all(np.isfinite(initial_state)):
                raise ValueError("initial_state values must be finite")
            tolerance = 1e-5 if self.precision == "f32" else 1e-12
            norm = float(np.sum(np.abs(initial_state) ** 2, dtype=np.float64))
            if abs(norm - 1.0) > tolerance:
                raise ValueError("initial_state must be normalized")
            return initial_state.copy()
        raise ValueError("unsupported initial_state type")

    def _apply_gate(self, state: np.ndarray, gate: Gate) -> None:
        dtype = state.dtype
        if gate.kind == "x":
            self._apply_single_qubit_matrix(
                state, gate.target, np.array([[0, 1], [1, 0]], dtype=dtype)
            )
        elif gate.kind == "y":
            self._apply_single_qubit_matrix(
                state, gate.target, np.array([[0, -1j], [1j, 0]], dtype=dtype)
            )
        elif gate.kind == "z":
            self._apply_single_qubit_matrix(
                state, gate.target, np.array([[1, 0], [0, -1]], dtype=dtype)
            )
        elif gate.kind == "h":
            self._apply_single_qubit_matrix(
                state,
                gate.target,
                np.array([[1, 1], [1, -1]], dtype=dtype) / np.sqrt(2),
            )
        elif gate.kind == "s":
            self._apply_single_qubit_matrix(
                state, gate.target, np.array([[1, 0], [0, 1j]], dtype=dtype)
            )
        elif gate.kind == "sdag":
            self._apply_single_qubit_matrix(
                state, gate.target, np.array([[1, 0], [0, -1j]], dtype=dtype)
            )
        elif gate.kind == "t":
            self._apply_single_qubit_matrix(
                state,
                gate.target,
                np.array([[1, 0], [0, np.exp(0.25j * np.pi)]], dtype=dtype),
            )
        elif gate.kind == "tdag":
            self._apply_single_qubit_matrix(
                state,
                gate.target,
                np.array([[1, 0], [0, np.exp(-0.25j * np.pi)]], dtype=dtype),
            )
        elif gate.kind in ("rx", "ry", "rz"):
            if gate.angle is None:
                raise ValueError(f"{gate.kind} gates require an angle")
            self._apply_rotation(state, gate.kind, gate.target, gate.angle)
        elif gate.kind == "sqrtx":
            self._apply_single_qubit_matrix(
                state,
                gate.target,
                np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], dtype=dtype),
            )
        elif gate.kind == "sqrty":
            self._apply_single_qubit_matrix(
                state,
                gate.target,
                np.array([[0.5 + 0.5j, -0.5 - 0.5j], [0.5 + 0.5j, 0.5 + 0.5j]], dtype=dtype),
            )
        elif gate.kind == "sqrtxdag":
            self._apply_single_qubit_matrix(
                state,
                gate.target,
                np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]], dtype=dtype),
            )
        elif gate.kind == "sqrtydag":
            self._apply_single_qubit_matrix(
                state,
                gate.target,
                np.array([[0.5 - 0.5j, 0.5 - 0.5j], [-0.5 + 0.5j, 0.5 - 0.5j]], dtype=dtype),
            )
        elif gate.kind == "global_phase":
            if gate.angle is None:
                raise ValueError("global_phase gates require an angle")
            state *= np.exp(1j * gate.angle)
        elif gate.kind == "pauli":
            for target, pauli in zip(gate.targets, gate.paulis, strict=True):
                matrix = {
                    "X": np.array([[0, 1], [1, 0]], dtype=dtype),
                    "Y": np.array([[0, -1j], [1j, 0]], dtype=dtype),
                    "Z": np.array([[1, 0], [0, -1]], dtype=dtype),
                }[pauli]
                self._apply_single_qubit_matrix(state, target, matrix)
        elif gate.kind == "pauli_rotation":
            if gate.angle is None:
                raise ValueError("pauli_rotation gates require an angle")
            self._apply_pauli_rotation(state, gate.targets, gate.paulis, gate.angle)
        elif gate.kind == "multi_controlled":
            if not isinstance(gate.matrix, MatrixPayload):
                raise ValueError("multi_controlled gates require a matrix")
            self._apply_multi_controlled(
                state, gate.controls, gate.target, np.asarray(gate.matrix.values, dtype=dtype)
            )
        elif gate.kind in ("u1", "u2", "u3"):
            self._apply_single_qubit_matrix(state, gate.target, self._u_matrix(gate))
        elif gate.kind == "cnot":
            if gate.control is None:
                raise ValueError("cnot gates require a control")
            self._apply_cnot(state, gate.control, gate.target)
        elif gate.kind == "cz":
            if gate.control is None:
                raise ValueError("cz gates require a control")
            self._apply_cz(state, gate.control, gate.target)
        elif gate.kind == "swap":
            if gate.control is None:
                raise ValueError("swap gates require a second target")
            self._apply_swap(state, gate.target, gate.control)
        elif gate.kind == "toffoli":
            if len(gate.controls) != 2:
                raise ValueError("toffoli gates require two controls")
            self._apply_toffoli(state, gate.controls[0], gate.controls[1], gate.target)
        elif gate.kind == "unitary_matrix":
            if not isinstance(gate.matrix, MatrixPayload):
                raise ValueError("unitary_matrix gates require a matrix")
            matrix = np.asarray(gate.matrix.values, dtype=dtype)
            if len(gate.targets) == 1:
                self._apply_single_qubit_matrix(state, gate.targets[0], matrix)
            elif len(gate.targets) == 2:
                self._apply_two_qubit_matrix(
                    state,
                    (gate.targets[0], gate.targets[1]),
                    matrix,
                )
            else:
                self._apply_arbitrary_unitary(state, gate.targets, matrix)
        else:
            raise ValueError(f"unsupported gate: {gate.kind}")

    def _u_matrix(self, gate: Gate) -> np.ndarray:
        dtype = np.complex64 if self.precision == "f32" else np.complex128
        if gate.kind == "u1":
            (lambda_,) = gate.params
            return np.array([[1, 0], [0, np.exp(1j * lambda_)]], dtype=dtype)
        if gate.kind == "u2":
            phi, lambda_ = gate.params
            return np.array(
                [
                    [1, -np.exp(1j * lambda_)],
                    [np.exp(1j * phi), np.exp(1j * (phi + lambda_))],
                ],
                dtype=dtype,
            ) / np.sqrt(2)
        theta, phi, lambda_ = gate.params
        return np.array(
            [
                [np.cos(theta / 2), -np.exp(1j * lambda_) * np.sin(theta / 2)],
                [
                    np.exp(1j * phi) * np.sin(theta / 2),
                    np.exp(1j * (phi + lambda_)) * np.cos(theta / 2),
                ],
            ],
            dtype=dtype,
        )

    def _apply_single_qubit_matrix(
        self,
        state: np.ndarray,
        target: int,
        matrix: np.ndarray,
    ) -> None:
        stride = 1 << target
        for base in range(0, len(state), stride << 1):
            for offset in range(stride):
                i0 = base + offset
                i1 = i0 + stride
                a0, a1 = state[i0], state[i1]
                state[i0] = matrix[0, 0] * a0 + matrix[0, 1] * a1
                state[i1] = matrix[1, 0] * a0 + matrix[1, 1] * a1

    def _apply_rotation(
        self,
        state: np.ndarray,
        kind: str,
        target: int,
        angle: float,
    ) -> None:
        dtype = state.dtype
        c = np.cos(angle / 2)
        s = np.sin(angle / 2)
        if kind == "rx":
            matrix = np.array([[c, -1j * s], [-1j * s, c]], dtype=dtype)
        elif kind == "ry":
            matrix = np.array([[c, -s], [s, c]], dtype=dtype)
        else:
            matrix = np.array(
                [[np.exp(-0.5j * angle), 0], [0, np.exp(0.5j * angle)]],
                dtype=dtype,
            )
        self._apply_single_qubit_matrix(state, target, matrix)

    def _apply_cnot(self, state: np.ndarray, control: int, target: int) -> None:
        for index in range(len(state)):
            if ((index >> control) & 1) and not ((index >> target) & 1):
                flipped = index | (1 << target)
                state[index], state[flipped] = state[flipped], state[index]

    def _apply_cz(self, state: np.ndarray, control: int, target: int) -> None:
        for index in range(len(state)):
            if ((index >> control) & 1) and ((index >> target) & 1):
                state[index] *= -1

    def _apply_swap(self, state: np.ndarray, target1: int, target2: int) -> None:
        for index in range(len(state)):
            bit1 = (index >> target1) & 1
            bit2 = (index >> target2) & 1
            if bit1 == 0 and bit2 == 1:
                swapped = index ^ ((1 << target1) | (1 << target2))
                state[index], state[swapped] = state[swapped], state[index]

    def _apply_toffoli(self, state: np.ndarray, control1: int, control2: int, target: int) -> None:
        for index in range(len(state)):
            controls_are_one = ((index >> control1) & 1) and ((index >> control2) & 1)
            if controls_are_one and not ((index >> target) & 1):
                flipped = index | (1 << target)
                state[index], state[flipped] = state[flipped], state[index]

    def _apply_two_qubit_matrix(
        self,
        state: np.ndarray,
        targets: tuple[int, int],
        matrix: np.ndarray,
    ) -> None:
        masks = (1 << targets[0], 1 << targets[1])
        for base in range(len(state)):
            if base & masks[0] or base & masks[1]:
                continue
            indices = (
                base,
                base | masks[0],
                base | masks[1],
                base | masks[0] | masks[1],
            )
            state[list(indices)] = matrix @ state[list(indices)]

    def _apply_pauli_rotation(
        self, state: np.ndarray, targets: tuple[int, ...], paulis: tuple[str, ...], angle: float
    ) -> None:
        flip_mask = 0
        for target, pauli in zip(targets, paulis, strict=True):
            if pauli in ("X", "Y"):
                flip_mask |= 1 << target
        source_state = state.copy()
        cosine = np.cos(angle / 2)
        sine = np.sin(angle / 2)
        for output in range(len(state)):
            source = output ^ flip_mask
            phase = 1.0 + 0.0j
            for target, pauli in zip(targets, paulis, strict=True):
                bit = (source >> target) & 1
                if pauli == "Y":
                    phase *= 1j if bit == 0 else -1j
                elif pauli == "Z" and bit:
                    phase *= -1
            transformed = phase * source_state[source]
            state[output] = cosine * source_state[output] - 1j * sine * transformed

    def _apply_multi_controlled(
        self, state: np.ndarray, controls: tuple[int, ...], target: int, matrix: np.ndarray
    ) -> None:
        target_mask = 1 << target
        for index in range(len(state)):
            if ((index >> target) & 1) or not all((index >> control) & 1 for control in controls):
                continue
            flipped = index | target_mask
            state[index], state[flipped] = (
                matrix[0, 0] * state[index] + matrix[0, 1] * state[flipped],
                matrix[1, 0] * state[index] + matrix[1, 1] * state[flipped],
            )

    def _apply_arbitrary_unitary(
        self, state: np.ndarray, targets: tuple[int, ...], matrix: np.ndarray
    ) -> None:
        masks = tuple(1 << target for target in targets)
        combinations = 1 << len(targets)
        for base in range(len(state)):
            if any(base & mask for mask in masks):
                continue
            indices = tuple(
                base | sum(mask for bit, mask in enumerate(masks) if (combination >> bit) & 1)
                for combination in range(combinations)
            )
            state[list(indices)] = matrix @ state[list(indices)]
