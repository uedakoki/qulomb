from collections.abc import MutableMapping
from typing import Any, cast

import pytest
from qulomb import UnsupportedDeviceError
from qulomb_quri import QulombSamplingBackend, SamplerInputError, create_vector_sampler
from qulomb_quri._types import CircuitLike
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.sampling import (
    create_concurrent_sampler_from_sampling_backend,
    create_sampler_from_sampling_backend,
)


def test_quri_sampling_factories_preserve_counts_and_job_order() -> None:
    backend = QulombSamplingBackend(device="cpu")
    sampler = create_sampler_from_sampling_backend(backend)
    concurrent = create_concurrent_sampler_from_sampling_backend(backend)
    zero = QuantumCircuit(2)
    two = QuantumCircuit(2)
    two.add_X_gate(1)
    assert sampler(two, 5) == {2: 5}
    assert list(concurrent([(two, 3), (zero, 0), (zero, 7)])) == [{2: 3}, {}, {0: 7}]


def test_job_preserves_counts_and_rng_sequence() -> None:
    backend = QulombSamplingBackend(device="cpu", precision="f64", seed=42)
    reference = create_vector_sampler(device="cpu", precision="f64", seed=42)
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    first = backend.sample(circuit, 100)
    second = backend.sample(circuit, 100)
    source = cast(CircuitLike, circuit)
    expected = reference(source, 100)
    assert second.result().counts == reference(source, 100)
    result = first.result()
    assert result.counts == expected
    assert not isinstance(result.counts, MutableMapping)
    assert first.result() is result
    assert backend.sample(circuit, 100).result().counts == reference(source, 100)


@pytest.mark.parametrize("shots", [-1, True, 1.5])
def test_invalid_shots_raise_during_submission(shots: Any) -> None:
    backend = QulombSamplingBackend(device="cpu")
    sampler = create_sampler_from_sampling_backend(backend)
    concurrent = create_concurrent_sampler_from_sampling_backend(backend)
    circuit = QuantumCircuit(1)
    with pytest.raises(SamplerInputError):
        sampler(circuit, shots)
    with pytest.raises(SamplerInputError):
        list(concurrent([(circuit, shots)]))


def test_device_error_propagates_at_submission_only_for_positive_shots() -> None:
    backend = QulombSamplingBackend(device="unknown")
    circuit = QuantumCircuit(1)
    assert backend.sample(circuit, 0).result().counts == {}
    with pytest.raises(UnsupportedDeviceError):
        backend.sample(circuit, 1)


def test_failed_submission_stops_iteration_and_reads_never_resubmit(monkeypatch) -> None:
    """Observe actual calls, including the position of the synchronous failure."""
    backend = QulombSamplingBackend(device="cpu")
    circuit = QuantumCircuit(1)
    calls = []
    failure = SamplerInputError("rejected request")

    def sample(subject, shots):
        assert subject is circuit
        calls.append(shots)
        if shots < 0:
            raise failure
        return {0: shots}

    monkeypatch.setattr(backend, "_sampler", sample)
    job = backend.sample(circuit, 3)
    concurrent = create_concurrent_sampler_from_sampling_backend(backend)
    with pytest.raises(SamplerInputError) as error:
        concurrent([(circuit, 1), (circuit, -1), (circuit, 2)])
    assert error.value is failure
    assert job.result() is job.result()
    assert job.result().counts == {0: 3}
    assert calls == [3, 1, -1]


def test_batch_failure_keeps_completed_rng_draw_and_skips_the_suffix() -> None:
    backend = QulombSamplingBackend(device="cpu", precision="f64", seed=7)
    concurrent = create_concurrent_sampler_from_sampling_backend(backend)
    reference = create_vector_sampler(device="cpu", precision="f64", seed=7)
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    source = cast(CircuitLike, circuit)

    def requests():
        yield circuit, 83
        yield circuit, -1
        pytest.fail("the failed batch pulled a later request")

    with pytest.raises(SamplerInputError):
        concurrent(requests())
    reference(source, 83)
    shots = [23, 0, 91]
    results = concurrent([(circuit, n) for n in shots])
    assert list(results) == [reference(source, n) for n in shots]
