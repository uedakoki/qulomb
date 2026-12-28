"""Public simulator facade and device error translation."""

from __future__ import annotations

import sys
from typing import NoReturn

import numpy as np

from ._error_translation import raise_public_native_error as _raise_public_native_error
from ._native import (
    NativeCircuit,
    NativeDensitySimulator,
    NativeSimulator,
    cuda_feature_enabled,
    vulkan_feature_enabled,
)
from ._prepared_state import _PreparedState
from ._protocols import Device, InitialStateKind, InitialStateSpec, Precision
from ._simulator_input import _SimulatorInputNormalizer
from .circuit import _CIRCUIT_SNAPSHOT_TOKEN, Circuit
from .errors import (
    ExecutionError,
    InvalidCircuitError,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
    category_for_code,
)
from .statevector import StateVector

_MAX_U32 = (1 << 32) - 1


def _native_circuit(circuit: Circuit) -> NativeCircuit:
    """Validate one immutable public circuit and expose its native snapshot."""
    if type(circuit) is not Circuit:
        raise InvalidCircuitError("circuit must be a Circuit")
    try:
        native = circuit._native
        valid_snapshot = circuit._snapshot_token is _CIRCUIT_SNAPSHOT_TOKEN and isinstance(
            native, NativeCircuit
        )
    except Exception:  # noqa: BLE001 - fabricated public objects must not leak raw errors.
        valid_snapshot = False
    if not valid_snapshot:
        raise InvalidCircuitError("circuit must be a Circuit")
    return native


def _raise_resource_allocation_error(exc: BaseException) -> NoReturn:
    raise ExecutionError(
        "resource allocation failed",
        error_code="resource_allocation_failed",
        category=category_for_code("resource_allocation_failed"),
    ) from exc


def _normalize_density_initial_state(
    initial_state: object, precision: Precision
) -> InitialStateSpec:
    """Normalize density input while leaving strided statevectors borrowed."""
    normalizer = _SimulatorInputNormalizer(precision)
    if not isinstance(initial_state, np.ndarray):
        return normalizer.normalize_initial_state(initial_state)

    array = np.asarray(initial_state).view()
    if array.flags.c_contiguous:
        return normalizer.normalize_initial_state(array)
    if type(array.ndim) is not int or array.ndim != 1:
        raise InvalidCircuitError(
            "initial_state shape must be (2**n,)",
            error_code="invalid_input",
        )

    if array.dtype not in (
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    ):
        raise UnsupportedCapabilityError(
            "initial_state dtype must match precision",
            error_code="unsupported_capability",
        )

    statevector = array.view()
    statevector.flags.writeable = False
    kind = (
        InitialStateKind.F32_STATEVECTOR
        if array.dtype == np.dtype(np.complex64)
        else InitialStateKind.F64_STATEVECTOR
    )
    return InitialStateSpec(kind, statevector=statevector)


class Simulator:
    """Simulator bound to an explicit device and precision, with no fallback.

    CPU, CUDA and Vulkan support `f32` and `f64` statevectors on capable devices.
    Metal supports `f32`. Linux CUDA and Vulkan require the corresponding build
    feature. Set `QULOMB_VULKAN_ADAPTER` to the exact physical GPU name.
    See the
    [backend contract](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md).
    """

    def __init__(self, device: Device | str, precision: Precision | str = Precision.F32) -> None:
        """Create a simulator for explicit `cpu`, `metal`, `cuda`, or `vulkan` execution."""
        try:
            self._device = Device(device)
        except (TypeError, ValueError) as exc:
            raise UnsupportedDeviceError(f"unsupported device: {device}") from exc
        if (self._device is Device.CUDA and not cuda_feature_enabled()) or (
            self._device is Device.VULKAN and not vulkan_feature_enabled()
        ):
            raise UnsupportedDeviceError(
                f"unsupported device: {self._device.value}",
                error_code="unsupported_capability",
                category="unsupported",
            )
        try:
            self._precision = Precision(precision)
        except (TypeError, ValueError) as exc:
            raise UnsupportedCapabilityError(f"unsupported precision: {precision}") from exc
        try:
            self._native = NativeSimulator(self._device.value, self._precision.value)
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def run(self, circuit: Circuit, initial_state: object = None) -> StateVector:
        """Execute an immutable `Circuit` and return a host `StateVector`.

        `initial_state` is `None` (zero state), a little-endian basis index, or
        a finite normalized NumPy array of shape `(2**circuit.n_qubits,)`.
        Array dtype must match precision (`complex64` / `complex128`); readonly
        and strided views are accepted and copied for execution. Inputs are not
        retained between calls. Invalid shape/range/finite/norm raises
        `InvalidCircuitError`; a valid dtype mismatch raises
        `UnsupportedCapabilityError`. Measurement requires `run_shots`.
        See [initial-state and error contracts](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#precision-and-initial-state).
        """
        return self._run_with_gate_fusion(circuit, initial_state, gate_fusion=True)

    def run_shots(self, circuit: Circuit, shots: int, *, seed: int | None = None) -> dict[int, int]:
        """Execute native shots with collapse; return sparse classical counts.

        Each shot starts at zero; final classical integer keys use bit 0 as LSB
        and the last write to each bit. `shots` is in `[0, sys.maxsize]`, `seed`
        is `None` or uint64, and both exclude `bool`. Invalid requests raise
        `InvalidCircuitError`. Zero shots returns `{}`; no measurement returns
        `{0: shots}`. A fixed seed reproduces the same backend's call, with no
        cross-backend bit-for-bit guarantee. See the
        [shot and backend error contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#sampling-and-measurements).
        """
        native_circuit = _native_circuit(circuit)
        normalized_shots = _SimulatorInputNormalizer.normalize_integer(
            shots,
            name="shots",
            maximum=sys.maxsize,
        )
        normalized_seed = (
            None
            if seed is None
            else _SimulatorInputNormalizer.normalize_integer(
                seed, name="seed", maximum=(1 << 64) - 1
            )
        )
        try:
            rows = self._native.run_shots(
                native_circuit,
                normalized_shots,
                normalized_seed,
            )
        except InvalidCircuitError:
            raise
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        try:
            counts: dict[int, int] = {}
            for limbs, count in rows:
                key = 0
                for limb_index, limb in enumerate(limbs):
                    key |= int(limb) << (64 * limb_index)
                counts[key] = int(count)
            return counts
        except MemoryError as exc:
            _raise_resource_allocation_error(exc)

    def _run_trajectory(
        self,
        circuit: Circuit,
        shots: int,
        seed: int,
        initial_state: object = None,
        channel_applications: tuple[tuple[int, tuple[int, ...], np.ndarray], ...] = (),
    ) -> list[tuple[int, int]]:
        """Run ordered generic Kraus applications through the native backend."""
        native_circuit = _native_circuit(circuit)
        normalized_shots = _SimulatorInputNormalizer.normalize_integer(
            shots,
            name="shots",
            maximum=(1 << 64) - 1,
        )
        normalized_seed = _SimulatorInputNormalizer.normalize_integer(
            seed,
            name="seed",
            maximum=(1 << 64) - 1,
        )
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            native_applications = [
                (after_gate, list(targets), operators)
                for after_gate, targets, operators in channel_applications
            ]
        except MemoryError as exc:
            _raise_resource_allocation_error(exc)
        try:
            return self._native.run_trajectory(
                native_circuit,
                normalized_shots,
                normalized_seed,
                *initial_state_spec.native_args(),
                native_applications,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _run_unfused(self, circuit: Circuit, initial_state: object = None) -> StateVector:
        """Execute `circuit` with internal gate fusion disabled."""
        return self._run_with_gate_fusion(circuit, initial_state, gate_fusion=False)

    def _run_no_readback(
        self,
        circuit: Circuit,
        initial_state: object = None,
        *,
        gate_fusion: bool = True,
    ) -> None:
        """Execute `circuit` without materializing a host-visible statevector."""
        native_circuit = _native_circuit(circuit)
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            self._native.run_no_readback(
                native_circuit,
                *initial_state_spec.native_args(),
                gate_fusion,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _estimate_batch(
        self, rows: list[tuple[Circuit | None, tuple[tuple[tuple[str, int], ...], ...]]]
    ) -> list[list[float]]:
        """Reduce ordered circuit rows, reusing the preceding state for None."""
        native_rows = [
            (None if circuit is None else _native_circuit(circuit), terms)
            for circuit, terms in rows
        ]
        try:
            return self._native.estimate_batch(native_rows)
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _prepare_state(
        self,
        circuit: Circuit,
        initial_state: object = None,
        *,
        gate_fusion: bool = True,
    ) -> _PreparedState:
        """Prepare one private state for repeated internal reductions."""
        native_circuit = _native_circuit(circuit)
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            native_state = self._native.prepare_state(
                native_circuit,
                *initial_state_spec.native_args(),
                gate_fusion,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        return _PreparedState(
            native_state,
            metal_n_qubits=(circuit._n_qubits if self._device is Device.METAL else None),
        )

    def _prepare_overlap_bra(
        self, ket: _PreparedState, circuit: Circuit, initial_state: object
    ) -> _PreparedState:
        """Account for the retained ket before allocating the bra on its device."""
        native_circuit = _native_circuit(circuit)
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            native_state = ket._native.prepare_overlap_bra(
                self._native, native_circuit, *initial_state_spec.native_args()
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        return _PreparedState(native_state)

    def _run_with_gate_fusion(
        self,
        circuit: Circuit,
        initial_state: object,
        *,
        gate_fusion: bool,
    ) -> StateVector:
        native_circuit = _native_circuit(circuit)
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            runner = self._native.run if gate_fusion else self._native.run_unfused
            native_state = runner(
                native_circuit,
                *initial_state_spec.native_args(),
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        return StateVector(native_state)

    def _probabilities(
        self,
        circuit: Circuit,
        initial_state: object = None,
    ) -> tuple[np.ndarray, float]:
        """Execute `circuit` and return probabilities with transfer timing."""
        native_circuit = _native_circuit(circuit)
        if self._device is Device.CPU and self._precision is Precision.F64:
            state = self.run(circuit, initial_state)
            return state.probabilities(), state._host_device_transfer_seconds()
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            return self._native.probabilities(
                native_circuit,
                *initial_state_spec.native_args(),
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _sample_counts(
        self,
        circuit: Circuit,
        shots: int,
        seed: int,
    ) -> tuple[np.ndarray, float, int]:
        """Execute native sampling and return dense counts with readback metrics."""
        normalized_shots = _SimulatorInputNormalizer.normalize_integer(shots, name="shots")
        normalized_seed = _SimulatorInputNormalizer.normalize_integer(
            seed, name="seed", maximum=_MAX_U32
        )
        native_circuit = _native_circuit(circuit)
        try:
            return self._native.sample_counts(
                native_circuit,
                normalized_shots,
                normalized_seed,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _sample_compact_counts(
        self,
        circuit: Circuit,
        shots: int,
        seed: int,
        initial_state: object = None,
    ) -> tuple[np.ndarray, float, int]:
        """Execute sampling through the checked compact native-counts bridge."""
        normalized_shots = _SimulatorInputNormalizer.normalize_integer(shots, name="shots")
        normalized_seed = _SimulatorInputNormalizer.normalize_integer(
            seed, name="seed", maximum=_MAX_U32
        )
        native_circuit = _native_circuit(circuit)
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            return self._native.sample_compact_counts(
                native_circuit,
                normalized_shots,
                normalized_seed,
                *initial_state_spec.native_args(),
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _sample_compact_counts_details(
        self,
        circuit: Circuit,
        shots: int,
        seed: int,
    ) -> tuple[np.ndarray, float, int, int, float, float]:
        """Return compact sampling plus exact C1 payload/timing evidence."""
        normalized_shots = _SimulatorInputNormalizer.normalize_integer(shots, name="shots")
        normalized_seed = _SimulatorInputNormalizer.normalize_integer(
            seed, name="seed", maximum=_MAX_U32
        )
        native_circuit = _native_circuit(circuit)
        try:
            return self._native._sample_compact_counts_details(
                native_circuit,
                normalized_shots,
                normalized_seed,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _ideal_counts(
        self,
        circuit: Circuit,
        shots: int,
        initial_state: object = None,
    ) -> tuple[np.ndarray, float, int]:
        """Execute native ideal sampling and return dense weighted counts with readback metrics."""
        normalized_shots = _SimulatorInputNormalizer.normalize_integer(shots, name="shots")
        native_circuit = _native_circuit(circuit)
        initial_state_spec = self._prepare_initial_state(circuit, initial_state)
        try:
            return self._native.ideal_counts(
                native_circuit,
                normalized_shots,
                *initial_state_spec.native_args(),
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _single_term_z_expectation(
        self,
        circuit: Circuit,
        z_qubits: tuple[int, ...],
    ) -> tuple[float, float, int]:
        """Execute `circuit` and return an unweighted Z-only expectation scalar."""
        native_circuit = _native_circuit(circuit)
        normalized_qubits = tuple(circuit._normalize_qubit(qubit) for qubit in z_qubits)
        try:
            return self._native.single_term_z_expectation(native_circuit, list(normalized_qubits))
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _single_term_z_expectation_with_strategy(
        self,
        circuit: Circuit,
        z_qubits: tuple[int, ...],
        strategy: str,
    ) -> tuple[float, float, int, int, int]:
        """Execute a benchmark-only Metal reduction strategy."""
        native_circuit = _native_circuit(circuit)
        normalized_qubits = tuple(circuit._normalize_qubit(qubit) for qubit in z_qubits)
        try:
            return self._native._single_term_z_expectation_with_strategy(
                native_circuit,
                list(normalized_qubits),
                strategy,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def _multi_term_z_expectations(
        self,
        circuit: Circuit,
        z_qubit_terms: tuple[tuple[int, ...], ...],
    ) -> tuple[tuple[float, ...], float, int]:
        """Execute once and return ordered unweighted Z-only expectations."""
        native_circuit = _native_circuit(circuit)
        normalized_terms = [
            [circuit._normalize_qubit(qubit) for qubit in z_qubits] for z_qubits in z_qubit_terms
        ]
        try:
            expectations, transfer_seconds, transfer_bytes = self._native.multi_term_z_expectations(
                native_circuit,
                normalized_terms,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        return tuple(expectations), transfer_seconds, transfer_bytes

    def _multi_term_z_expectations_with_strategy(
        self,
        circuit: Circuit,
        z_qubit_terms: tuple[tuple[int, ...], ...],
        strategy: str,
    ) -> tuple[tuple[float, ...], float, int, int, int]:
        """Execute benchmark-only Metal reductions from one prepared state."""
        native_circuit = _native_circuit(circuit)
        normalized_terms = [
            [circuit._normalize_qubit(qubit) for qubit in z_qubits] for z_qubits in z_qubit_terms
        ]
        try:
            expectations, transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes = (
                self._native._multi_term_z_expectations_with_strategy(
                    native_circuit,
                    normalized_terms,
                    strategy,
                )
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        return (
            tuple(expectations),
            transfer_seconds,
            transfer_bytes,
            dispatch_count,
            temporary_bytes,
        )

    def _prepare_initial_state(
        self,
        circuit: Circuit,
        initial_state: object,
    ) -> InitialStateSpec:
        """Preserve the private method signature while delegating normalization."""
        return _SimulatorInputNormalizer(self._precision).normalize_initial_state(initial_state)

    @staticmethod
    def _preflight_density_matrix(
        circuit: Circuit,
        *,
        device: Device | str,
        precision: Precision | str,
        initial_state: np.ndarray | None = None,
        channel_specs: tuple[tuple[int, tuple[int, ...], int], ...] = (),
        probabilities: bool = False,
        pauli_terms: tuple[tuple[tuple[str, int], ...], ...] = (),
        max_memory_bytes: int | None = None,
        adapter_owned_bytes: int = 0,
    ) -> None:
        """Validate a borrowed QURI density request and check its total peak."""
        native_circuit = _native_circuit(circuit)
        try:
            normalized_precision = Precision(precision)
        except (TypeError, ValueError) as exc:
            raise UnsupportedCapabilityError(f"unsupported precision: {precision}") from exc
        state64 = None
        if initial_state is not None:
            if not isinstance(initial_state, np.ndarray) or initial_state.dtype != np.dtype(
                np.complex128
            ):
                raise InvalidCircuitError("QURI state vector must use complex128 storage")
            state64 = np.asarray(initial_state).view()
            state64.flags.writeable = False
        native = NativeDensitySimulator(str(device), normalized_precision.value)
        try:
            native.preflight(
                native_circuit,
                state64,
                [
                    (after_gate, list(targets), operator_count)
                    for after_gate, targets, operator_count in channel_specs
                ],
                probabilities,
                [[(pauli, qubit) for pauli, qubit in term] for term in pauli_terms],
                max_memory_bytes,
                adapter_owned_bytes,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    @staticmethod
    def _run_density_matrix(
        circuit: Circuit,
        *,
        device: Device | str,
        precision: Precision | str,
        initial_state: object = None,
        channel_applications: tuple[tuple[int, tuple[int, ...], np.ndarray], ...] = (),
        probabilities: bool = False,
        pauli_terms: tuple[tuple[tuple[str, int], ...], ...] = (),
        max_memory_bytes: int | None = None,
        adapter_owned_bytes: int = 0,
    ) -> tuple[np.ndarray | None, tuple[float, ...], float]:
        """Run one private QURI density request on the selected native backend."""
        native_circuit = _native_circuit(circuit)
        try:
            normalized_precision = Precision(precision)
        except (TypeError, ValueError) as exc:
            raise UnsupportedCapabilityError(f"unsupported precision: {precision}") from exc
        initial_state_spec = _normalize_density_initial_state(initial_state, normalized_precision)
        native = NativeDensitySimulator(str(device), normalized_precision.value)
        try:
            probabilities_result, expectations, trace = native.run(
                native_circuit,
                *initial_state_spec.native_args(),
                [
                    (after_gate, list(targets), matrices)
                    for after_gate, targets, matrices in channel_applications
                ],
                probabilities,
                [[(pauli, qubit) for pauli, qubit in term] for term in pauli_terms],
                max_memory_bytes,
                adapter_owned_bytes,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        return (
            probabilities_result,
            tuple(expectations),
            trace,
        )
