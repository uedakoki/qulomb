"""A positive QURI boundary witness with independently labeled amplitudes."""

import os
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import quri_parts.circuit as quri
from qulomb import Simulator
from qulomb_quri import (
    CircuitConversionError,
    UnsupportedGateError,
    convert_circuit,
    create_density_matrix_sampler,
    create_stochastic_vector_sampler,
    evaluate_state_to_vector,
)
from qulomb_quri._types import CircuitLike
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.state import QuantumStateVector


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
                reason="requires the physical CUDA test gate",
            ),
        ),
        pytest.param("metal", marks=pytest.mark.requires_metal),
    ],
)
def test_quri_permutations_preserve_complex_amplitudes(device: str) -> None:
    """Controls, distinct targets and both components survive public conversion."""
    n = 5
    initial = np.zeros(2**n, dtype=np.complex128)
    source = [0, 1, 4, 17]
    values = [0.5, 0.5j, -0.5, -0.5j]
    initial[source] = values
    circuit = QuantumCircuit(n)
    circuit.add_CNOT_gate(0, 4)
    circuit.add_SWAP_gate(4, 2)
    circuit.add_TOFFOLI_gate(0, 2, 4)
    # Track labeled basis indices in order: CNOT sends 1/17 to 17/1,
    # SWAP sends 17/4 to 5/16, only 5 then has both Toffoli controls.
    target = [0, 21, 16, 1]
    expected = np.zeros_like(initial)
    expected[target] = values

    state = QuantumStateVector(n, vector=initial, circuit=circuit)
    got = evaluate_state_to_vector(state, device=device)
    np.testing.assert_array_equal(got.vector, expected)
    assert not tuple(got.circuit.gates)
    np.testing.assert_array_equal(state.vector, initial)


def _permutation_circuit(
    n: int,
    targets: list[int],
    table: list[int],
    diagonal: list[complex] | None,
    controls: tuple[int, ...] = (),
    values: tuple[int, ...] = (),
) -> CircuitLike:
    circuit = QuantumCircuit(n)
    payload = SimpleNamespace(table=table, diagonal=diagonal)
    if hasattr(quri, "Permutation"):
        circuit.add_gate(
            quri.Permutation(targets, quri.PermutationTable(table, diagonal), controls, values)
        )
        return cast(CircuitLike, circuit)
    if os.environ.get("QULOMB_REQUIRE_SDK_PERMUTATION") == "1":
        pytest.fail("The selected QURI SDK does not export Permutation")
    gate = SimpleNamespace(
        name="Permutation",
        target_indices=targets,
        control_indices=controls,
        control_values=values,
        permutation=payload,
    )
    return cast(CircuitLike, SimpleNamespace(qubit_count=n, gates=[gate]))


def test_single_bit_permutation() -> None:
    circuit = _permutation_circuit(1, [0], [1, 0], [1, 1])
    actual = Simulator(device="cpu").run(convert_circuit(circuit))
    np.testing.assert_array_equal(actual.to_numpy(), [0, 1])


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("controls, values", [((), ()), ((3, 1), (0, 1)), ((1, 3), (0, 1))])
@pytest.mark.parametrize(
    "device", os.environ.get("QULOMB_TEST_PRECISION_DEVICES", "cpu").split(",")
)
def test_permutation_by_output_phase(device, precision, controls, values) -> None:
    table = [5, 6, 0, 3, 7, 2, 4, 1]
    diagonal = [1, 1j, -1, -1j, 0.6 + 0.8j, 1, -1j, 1j]
    targets = [4, 0, 2]
    circuit = _permutation_circuit(5, targets, table, diagonal, controls, values)
    initial = np.arange(32) + 1j * np.arange(32)[::-1]
    initial /= np.linalg.norm(initial)
    expected = initial.copy()
    labels = [0, 16, 1, 17, 4, 20, 5, 21]
    for other in [0, 2, 8, 10]:
        if any(other >> bit & 1 != value for bit, value in zip(controls, values, strict=True)):
            continue
        for source, destination in enumerate(table):
            expected[other + labels[destination]] = (
                initial[other + labels[source]] * diagonal[destination]
            )
    actual = Simulator(device=device, precision=precision).run(
        convert_circuit(circuit),
        initial_state=initial.astype(np.complex64) if precision == "f32" else initial,
    )
    np.testing.assert_allclose(
        actual.to_numpy(), expected, atol=1e-7 if precision == "f32" else 1e-14
    )


@pytest.mark.parametrize(
    "table,diagonal,values",
    [
        ([0, 0], None, [0]),
        ([0, 2], None, [0]),
        ([0], None, [0]),
        ([1, False], None, [0]),
        ([1, 0], [1], [0]),
        ([1, 0], [1, 0], [0]),
        ([1, 0], [1, float("nan")], [0]),
        ([1, 0], None, [2]),
        ([1, 0], None, []),
    ],
)
def test_invalid_permutation_payload(table, diagonal, values) -> None:
    gate = SimpleNamespace(
        name="Permutation",
        target_indices=[0],
        control_indices=[1],
        control_values=values,
        permutation=SimpleNamespace(table=table, diagonal=diagonal),
    )
    with pytest.raises(CircuitConversionError, match="Permutation"):
        convert_circuit(SimpleNamespace(qubit_count=2, gates=[gate]))


@pytest.mark.parametrize(
    "factory", [create_density_matrix_sampler, create_stochastic_vector_sampler]
)
def test_noisy_permutation_requires_a_native_noise_boundary(factory) -> None:
    circuit = _permutation_circuit(1, [0], [1, 0], None)
    with pytest.raises(UnsupportedGateError, match="Permutation"):
        factory(NoiseModel(), device="cpu")(circuit, 1)


@pytest.mark.parametrize(
    "targets, controls",
    [([0, 0], []), ([0], [0]), ([0], [1, 1]), ([2], []), ([0], [2])],
)
def test_permutation_rejects_invalid_wires(targets, controls) -> None:
    gate = SimpleNamespace(
        name="Permutation",
        target_indices=targets,
        control_indices=controls,
        control_values=[1] * len(controls),
        permutation=SimpleNamespace(table=list(range(1 << len(targets))), diagonal=None),
    )
    with pytest.raises(CircuitConversionError, match="Permutation"):
        convert_circuit(SimpleNamespace(qubit_count=2, gates=[gate]))
