import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qulomb import Circuit, CircuitBuilder, DeviceUnavailableError, Simulator

from tests.support.marginal import assert_marginal_preserves_small_weights

_MEASUREMENT_FIXTURE: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "mid_circuit_measurement_cases.json").read_text()
)


def _build_measurement_fixture_circuit(case: dict[str, Any]) -> Circuit:
    builder = CircuitBuilder(case["n_qubits"], case["n_clbits"])
    for operation in case["operations"]:
        if gate := operation.get("gate"):
            if gate in {"x", "h"}:
                getattr(builder, gate)(operation["target"])
            elif gate == "cnot":
                builder.cnot(operation["control"], operation["target"])
            else:
                raise AssertionError(f"unknown fixture gate: {gate}")
        else:
            measurement = operation["measure"]
            builder.measure(measurement["targets"], measurement["cbits"])
    return builder.build()


def _assert_measurement_fixture_counts(
    counts: dict[int, int],
    invariants: dict[str, Any],
    shots: int,
) -> None:
    assert sum(counts.values()) == shots
    if "exact_key" in invariants:
        assert counts == {invariants["exact_key"]: shots}
    if "exact_set_bits" in invariants:
        assert counts == {
            sum(1 << bit for bit in invariants["exact_set_bits"]): shots,
        }
    if "allowed_keys" in invariants:
        assert set(counts) <= set(invariants["allowed_keys"])
    for key, probability in invariants.get("probabilities", {}).items():
        assert counts.get(int(key), 0) / shots == pytest.approx(
            probability,
            abs=invariants["absolute_tolerance"],
        )


@pytest.mark.requires_metal
def test_metal_run_shots_matches_the_frozen_measurement_fixture() -> None:
    shots = 4096
    seed = 0x8123_4567_89AB_CDEF
    for case in _MEASUREMENT_FIXTURE["cases"]:
        circuit = _build_measurement_fixture_circuit(case)
        metal = Simulator(device="metal", precision="f32")
        counts = metal.run_shots(circuit, shots, seed=seed)
        assert counts == metal.run_shots(circuit, shots, seed=seed)
        _assert_measurement_fixture_counts(counts, case["invariants"], shots)

        cpu_counts = Simulator(device="cpu", precision="f32").run_shots(
            circuit,
            shots,
            seed=seed,
        )
        _assert_measurement_fixture_counts(cpu_counts, case["invariants"], shots)
        if "probabilities" not in case["invariants"]:
            assert counts == cpu_counts


@pytest.mark.requires_metal
def test_metal_measured_counts_preserve_ordered_writes_across_three_limbs() -> None:
    circuit = (
        CircuitBuilder(3, n_clbits=130)
        .x(2)
        .measure([2, 0], [65, 64])
        .measure(2, 128)
        .x(0)
        .measure([2, 0], [127, 63])
        .x(2)
        .measure(2, 128)
        .measure(0, 129)
        .build()
    )
    sim = Simulator("metal", "f32")
    seed = (1 << 64) - 1
    raw = sim._native.run_shots(circuit._native, 7, seed)
    assert raw == [([1 << 63, (1 << 63) + 2, 2], 7)]
    assert sim.run_shots(circuit, 7, seed=seed) == {sum(1 << bit for bit in (63, 65, 127, 129)): 7}


def test_metal_unavailability_is_explicit(monkeypatch) -> None:
    monkeypatch.setenv("QULOMB_FORCE_METAL_UNAVAILABLE", "1")
    with pytest.raises(DeviceUnavailableError):
        Simulator(device="metal")


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_bell_state() -> None:
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    cpu = Simulator(device="cpu").run(circuit).to_numpy()
    metal = Simulator(device="metal").run(circuit).to_numpy()
    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_mixed_sequence() -> None:
    circuit = CircuitBuilder(2).h(0).rz(0, 0.37).cnot(0, 1).x(1).build()
    cpu = Simulator(device="cpu").run(circuit).to_numpy()
    metal = Simulator(device="metal").run(circuit).to_numpy()
    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_basis_initial_state() -> None:
    circuit = CircuitBuilder(2).x(0).build()
    cpu = Simulator(device="cpu").run(circuit, initial_state=2).to_numpy()
    metal = Simulator(device="metal").run(circuit, initial_state=2).to_numpy()

    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_statevector_initial_state_and_copies_input() -> None:
    circuit = CircuitBuilder(1).h(0).build()
    initial = np.array([0, 1], dtype=np.complex64)
    cpu = Simulator(device="cpu").run(circuit, initial_state=initial).to_numpy()
    metal_state = Simulator(device="metal").run(circuit, initial_state=initial)
    initial[:] = 0

    np.testing.assert_allclose(metal_state.to_numpy(), cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_metal_statevector_to_numpy_view_matches_cpu_and_is_readonly() -> None:
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    cpu = Simulator(device="cpu").run(circuit).to_numpy()
    metal_view = Simulator(device="metal").run(circuit).to_numpy_view()

    assert metal_view.dtype == np.complex64
    assert metal_view.shape == (4,)
    assert metal_view.flags.writeable is False
    np.testing.assert_allclose(metal_view, cpu, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match=r"read-only|assignment destination is read-only"):
        metal_view[0] = 0


@pytest.mark.requires_metal
def test_metal_reports_host_device_transfer_time() -> None:
    state = Simulator(device="metal").run(CircuitBuilder(1).h(0).build())

    assert state._host_device_transfer_seconds() >= 0.0


@pytest.mark.requires_metal
def test_metal_private_single_term_z_expectation_returns_scalar_boundary() -> None:
    circuit = CircuitBuilder(2).x(0).build()
    expectation, transfer_seconds, transfer_bytes = Simulator(
        device="metal"
    )._single_term_z_expectation(circuit, (0, 1))

    assert abs(expectation - (-1.0)) <= 1e-5
    assert transfer_seconds >= 0.0
    assert transfer_bytes == 4


@pytest.mark.requires_metal
def test_metal_private_reduction_strategies_report_comparison_metrics() -> None:
    circuit = CircuitBuilder(9).h(0).cnot(0, 1).x(8).build()
    simulator = Simulator(device="metal")

    results = {
        strategy: simulator._single_term_z_expectation_with_strategy(
            circuit,
            (0, 1, 8),
            strategy,
        )
        for strategy in ("pairwise", "block", "fused_block")
    }

    for (
        expectation,
        transfer_seconds,
        transfer_bytes,
        dispatch_count,
        temporary_bytes,
    ) in results.values():
        assert abs(expectation - (-1.0)) <= 1e-5
        assert transfer_seconds >= 0.0
        assert transfer_bytes == 4
        assert dispatch_count > 0
        assert temporary_bytes > 0
    assert results["block"][3] < results["pairwise"][3]
    assert results["fused_block"][3] < results["pairwise"][3]
    assert results["fused_block"][4] < results["block"][4]


@pytest.mark.requires_metal
def test_metal_private_multi_term_reduction_strategies_keep_small_vector_readback() -> None:
    circuit = CircuitBuilder(9).h(0).cnot(0, 1).x(8).build()
    terms = ((0, 1), (0, 8), (8,), (0, 1, 8))
    simulator = Simulator(device="metal")

    for strategy in ("pairwise", "block", "fused_block"):
        expectations, _, transfer_bytes, dispatch_count, temporary_bytes = (
            simulator._multi_term_z_expectations_with_strategy(circuit, terms, strategy)
        )
        assert expectations == pytest.approx((1.0, 0.0, -1.0, -1.0), abs=1e-5)
        assert transfer_bytes == len(terms) * np.dtype(np.float32).itemsize
        assert dispatch_count >= len(terms)
        assert temporary_bytes > 0


@pytest.mark.requires_metal
def test_metal_prepared_marginal_probabilities_preserve_subset_order_and_accounting() -> None:
    circuit = CircuitBuilder(2).x(0).h(1).build()
    prepared = Simulator(device="metal")._prepare_state(circuit)

    try:
        values = prepared._marginal_probabilities((1, 0))
        assert values[0] == pytest.approx((0.0, 0.0, 0.5, 0.5))
        assert values[2] == 4 * np.dtype(np.float32).itemsize
        assert values[3] == 1

        empty = prepared._marginal_probabilities(())
        assert empty[0] == pytest.approx((1.0,))

        accounting = prepared._accounting()
        assert accounting["estimated_readback_bytes"] == 5 * np.dtype(np.float32).itemsize
        assert accounting["actual_readback_bytes"] == 5 * np.dtype(np.float32).itemsize
    finally:
        prepared.dispose()


@pytest.mark.requires_metal
@pytest.mark.parametrize(
    ("subset", "expected"),
    [((2, 0), (0.0, 0.25, 0.5, 0.25)), ((0, 2), (0.0, 0.5, 0.25, 0.25))],
)
def test_metal_prepared_marginal_sums_shared_outcomes(
    subset: tuple[int, int], expected: tuple[float, ...]
) -> None:
    initial = np.array([0, 0.5, 0, 0.5j, 0.5, 0.5, 0, 0], dtype=np.complex64)
    prepared = Simulator(device="metal")._prepare_state(CircuitBuilder(3).build(), initial)
    try:
        values, _, _, dispatches, _ = prepared._marginal_probabilities(subset)
        assert dispatches == 1
        assert values == expected
    finally:
        prepared.dispose()


@pytest.mark.requires_metal
def test_metal_prepared_marginal_preserves_small_weights() -> None:
    assert_marginal_preserves_small_weights("metal", "f32")


@pytest.mark.requires_metal
def test_metal_prepared_marginal_probabilities_reject_invalid_subset_atomically() -> None:
    prepared = Simulator(device="metal")._prepare_state(CircuitBuilder(2).build())
    before = prepared._accounting()
    try:
        with pytest.raises(ValueError, match="non-negative"):
            prepared._marginal_probabilities((-1,))
        with pytest.raises(ValueError, match="unique"):
            prepared._marginal_probabilities((0, 0))
        with pytest.raises(ValueError, match="out of range"):
            prepared._marginal_probabilities((2,))
        assert prepared._accounting() == before
    finally:
        prepared.dispose()


@pytest.mark.requires_metal
def test_metal_prepared_all_z_reduction_matches_cpu_pairwise_metrics() -> None:
    circuit = CircuitBuilder(3).h(0).cnot(0, 1).x(2).build()
    terms = ((0,), (1,), (0, 2))
    cpu = Simulator(device="cpu")._prepare_state(circuit)
    metal = Simulator(device="metal")._prepare_state(circuit)

    try:
        expected = cpu._multi_term_z_expectations(terms)
        actual = metal._multi_term_z_expectations(terms)

        assert actual[0] == pytest.approx(expected[0], abs=1e-5)
        assert actual[2] == len(terms) * np.dtype(np.float32).itemsize
        assert actual[3] == len(terms) * 3
        assert actual[4] > 0
    finally:
        cpu.dispose()
        metal.dispose()


@pytest.mark.requires_metal
def test_metal_general_pauli_expectations_match_cpu_with_small_vector_readback() -> None:
    circuit = CircuitBuilder(3).h(0).s(0).rx(1, 0.37).cnot(0, 2).ry(2, -0.41).build()
    terms = (
        (("X", 0), ("Y", 1), ("Z", 2)),
        (("Y", 0), ("Y", 2)),
        (("Z", 1), ("X", 2)),
        (("Y", 0), ("Y", 2)),
    )

    with (
        Simulator(device="cpu")._prepare_state(circuit) as cpu_state,
        Simulator(device="metal")._prepare_state(circuit) as metal_state,
    ):
        cpu, _, _, _, _ = cpu_state._general_pauli_expectations(terms)
        metal, transfer_seconds, transfer_bytes, _, _ = metal_state._general_pauli_expectations(
            terms
        )

    assert metal == pytest.approx(cpu, abs=1e-5)
    assert transfer_seconds >= 0.0
    assert transfer_bytes == len(terms) * np.dtype(np.float32).itemsize


@pytest.mark.requires_metal
def test_metal_private_sample_counts_are_reproducible_and_dense() -> None:
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    simulator = Simulator(device="metal")

    first, transfer_seconds, transfer_bytes = simulator._sample_counts(circuit, shots=256, seed=123)
    second, _, _ = simulator._sample_counts(circuit, shots=256, seed=123)

    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.uint32
    assert first.shape == (4,)
    assert int(np.sum(first)) == 256
    assert set(np.nonzero(first)[0]) <= {0, 3}
    assert transfer_seconds >= 0.0
    assert transfer_bytes == 4 * np.dtype(np.uint32).itemsize


@pytest.mark.requires_metal
def test_metal_private_ideal_counts_match_cpu_distribution_payload() -> None:
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    weighted_counts, transfer_seconds, transfer_bytes = Simulator(device="metal")._ideal_counts(
        circuit,
        shots=100,
    )

    np.testing.assert_allclose(weighted_counts, np.array([50.0, 0.0, 0.0, 50.0], dtype=np.float32))
    assert weighted_counts.dtype == np.float32
    assert transfer_seconds >= 0.0
    assert transfer_bytes == 4 * np.dtype(np.float32).itemsize


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_extended_gate_sequence() -> None:
    circuit = (
        CircuitBuilder(2)
        .h(0)
        .y(0)
        .z(0)
        .s(0)
        .sdag(0)
        .t(0)
        .tdag(0)
        .rx(0, 0.31)
        .ry(0, -0.27)
        .cz(0, 1)
        .swap(0, 1)
        .build()
    )
    cpu = Simulator(device="cpu").run(circuit).to_numpy()
    metal = Simulator(device="metal").run(circuit).to_numpy()

    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_v2_gate_sequence() -> None:
    circuit = (
        CircuitBuilder(3)
        .sqrtx(0)
        .sqrty(1)
        .u1(0, 0.7)
        .u2(1, 0.2, 0.3)
        .u3(2, 0.4, 0.5, 0.6)
        .toffoli(0, 1, 2)
        .unitary_matrix((1, 0), np.eye(4, dtype=np.complex64))
        .build()
    )
    cpu = Simulator(device="cpu").run(circuit).to_numpy()
    metal = Simulator(device="metal").run(circuit).to_numpy()

    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_mixed_pauli_rotation() -> None:
    circuit = CircuitBuilder(3).h(0).pauli_rotation((2, 0, 1), ("X", "Y", "Z"), 0.713).build()
    cpu = Simulator(device="cpu").run(circuit).to_numpy()
    metal = Simulator(device="metal").run(circuit).to_numpy()
    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_metal_matches_cpu_for_nontrivial_three_target_unitary() -> None:
    matrix = np.eye(8, dtype=np.complex64)
    matrix[0, 0] = 0
    matrix[0, 5] = 1
    matrix[5, 5] = 0
    matrix[5, 0] = 1
    circuit = CircuitBuilder(3).unitary_matrix((2, 0, 1), matrix).build()
    cpu = Simulator(device="cpu").run(circuit).to_numpy()
    metal = Simulator(device="metal").run(circuit).to_numpy()
    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)
