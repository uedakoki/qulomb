"""Check correlated weighted operations from QURI through public CPU results."""

from hashlib import sha256
from importlib.metadata import version
from inspect import getsource
from itertools import product
from pathlib import Path

import numpy as np
import qulomb_quri
from qulomb import _native
from qulomb_quri import (
    CircuitConversionError,
    create_density_matrix_estimator,
    create_density_matrix_ideal_state_sampler,
    create_stochastic_vector_state_sampler,
    density,
    sampler,
)
from qulomb_quri import _density_noise as adapter
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import (
    BitFlipNoise,
    BitPhaseFlipNoise,
    DepolarizingNoise,
    GateNoiseInstruction,
    GeneralDepolarizingNoise,
    NoiseModel,
    PauliNoise,
    PhaseFlipNoise,
    ProbabilisticNoise,
)
from quri_parts.core.operator import PAULI_IDENTITY, pauli_label
from quri_parts.core.state import QuantumStateVector
from quri_parts.rust import quri_parts_rust

_WIDTH = 3
_WIRES = (2, 0)  # Local bit 0 is q2, not the numerically smallest wire.
_I = np.eye(2)
_X = np.array([[0, 1], [1, 0]])
_REAL_Y = np.array([[0, -1], [1, 0]])
_Y = 1j * _REAL_Y
_Z = np.diag([1, -1])
_PAULIS = (_I, _X, _Y, _Z)
_LOCAL_I = np.eye(4)
_LOCAL_CONTROLLED_X = _LOCAL_I[[0, 3, 2, 1], :]
_LOCAL_CONTROLLED_Z = np.diag([1, 1, 1, -1])
_WEIGHTS = (0.25, 0.0625, 0.0)
_PAULI_TERMS = (np.kron(_Z, _Y), np.kron(_I, _X), np.kron(_X, _Z))
_REAL_TERMS = (np.kron(_Z, _REAL_Y), _PAULI_TERMS[1], _PAULI_TERMS[2])
_COMPLETE_WEIGHTS = (*_WEIGHTS, 0.6875)

type _Stage = tuple[tuple[float, np.ndarray], ...]


def _require(condition: bool, message: object) -> None:
    if not condition:
        raise AssertionError(message)


def _check_public_factories() -> None:
    # The guarded adapters must be the objects a user actually imports.
    # A wrapper at the package boundary could otherwise drop the NoiseModel
    # while leaving every private input and executor seam unchanged.
    package = Path(__file__).resolve().parents[2] / "python" / "qulomb_quri"
    for module, name in (
        (qulomb_quri, "__init__"),
        (density, "density"),
        (sampler, "sampler"),
        (adapter, "_density_noise"),
    ):
        _require(Path(module.__file__).resolve() == package / f"{name}.py", f"wrong source: {name}")

    for implementation, names in (
        (
            density,
            (
                "create_density_matrix_estimator",
                "create_density_matrix_sampler",
                "create_density_matrix_ideal_sampler",
                "create_density_matrix_state_sampler",
                "create_density_matrix_ideal_state_sampler",
            ),
        ),
        (
            sampler,
            ("create_stochastic_vector_sampler", "create_stochastic_vector_state_sampler"),
        ),
    ):
        for name in names:
            factory = getattr(implementation, name)
            _require(
                name in qulomb_quri.__all__
                and getattr(qulomb_quri, name, None) is factory
                and factory.__name__ == name
                and Path(factory.__code__.co_filename).resolve() == Path(implementation.__file__),
                f"public noise factory no longer reaches the checked adapter: {name}",
            )


def _embed(local: np.ndarray, wires: tuple[int, ...]) -> np.ndarray:
    # Build axes as a tensor in the declared local order and independently
    # transpose to physical MSB-first axes. No runtime target masks/offsets.
    other = tuple(q for q in range(_WIDTH) if q not in wires)
    axis_wires = (*reversed(other), *reversed(wires))
    physical = tuple(axis_wires.index(q) for q in reversed(range(_WIDTH)))
    tensor = np.kron(np.eye(2 ** len(other)), local).reshape((2,) * (2 * _WIDTH))
    return tensor.transpose((*physical, *(i + _WIDTH for i in physical))).reshape(2**_WIDTH, -1)


def _branch_payload(weights: tuple[float, ...], matrices: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.array([np.sqrt(p) * m for p, m in zip(weights, matrices, strict=True)])


def _compose(state: np.ndarray, *stages: _Stage) -> np.ndarray:
    paths = [(1.0, state)]
    for stage in stages:
        paths = [(p * q, _embed(k, _WIRES) @ v) for p, v in paths for q, k in stage if q]
    return sum(p * np.outer(v, v.conj()) for p, v in paths)


def _payload(
    circuit: QuantumCircuit,
    model: NoiseModel,
    precision: str,
    expected: tuple[np.ndarray, ...],
) -> None:
    plan = adapter._plan_noise_model(model, circuit, qubit_count=_WIDTH, precision=precision)
    material, _ = adapter._materialize_noise_plan(plan)
    _require(len(material) == len(expected), "visited each noise exactly once")
    for (boundary, targets, branches), want in zip(material, expected, strict=True):
        _require(boundary == 1 and targets == _WIRES, "ordered targets across QURI/PyO3")
        np.testing.assert_array_equal(branches, want, err_msg="source branch weights or order")


def _outputs(
    circuit: QuantumCircuit,
    model: NoiseModel,
    precision: str,
    vector: np.ndarray,
    reference: np.ndarray,
) -> None:
    state = QuantumStateVector(_WIDTH, vector=vector, circuit=circuit)
    kwargs = {"device": "cpu", "precision": precision}
    sampler = create_density_matrix_ideal_state_sampler(model, **kwargs)
    estimate = create_density_matrix_estimator(model, **kwargs)
    stochastic = create_stochastic_vector_state_sampler(model, **kwargs, seed=812)
    diag = reference.diagonal().real
    count = sampler(state, 64)
    dense = [count.get(i, 0) for i in range(len(diag))]
    tolerance = 1e-5 if precision == "f32" else 1e-12
    np.testing.assert_allclose(dense, diag * 64, atol=tolerance, rtol=0)

    for choice in product(range(4), repeat=_WIDTH):
        observables = tuple((q, _PAULIS[i]) for q, i in enumerate(choice) if i)
        matrix = np.eye(2**_WIDTH)
        for q, m in observables:
            matrix = _embed(m, (q,)) @ matrix
        label = " ".join(f"{'IXYZ'[i]}{q}" for q, i in enumerate(choice) if i)
        expected = np.trace(matrix @ reference)
        result = estimate(pauli_label(label) if label else PAULI_IDENTITY, state)
        _require(abs(result.value - expected) <= tolerance and result.error == 0, label)

    shots = stochastic(state, 64)
    _require(sum(shots.values()) == 64 and set(shots) <= set(np.flatnonzero(diag)), "support")
    np.testing.assert_array_equal(state.vector, vector)


def _model_inputs() -> tuple[GateNoiseInstruction, ...]:
    labels = {"qubit_indices": _WIRES, "target_gates": ("CNOT",)}
    pauli = PauliNoise([[2, 3], [1, 0], [3, 1]], _WEIGHTS, **labels)
    general = ProbabilisticNoise([m.real.tolist() for m in _REAL_TERMS], _WEIGHTS, **labels)
    controlled = ProbabilisticNoise([_LOCAL_CONTROLLED_Z.tolist()], [1.0], **labels)
    depolarizing = GeneralDepolarizingNoise(15 / 64, 2, **labels)
    _require(tuple(pauli.prob_list) == _WEIGHTS, "Pauli completion belongs to adapter")
    _require(tuple(general.prob_list) == _COMPLETE_WEIGHTS, "QURI completes matrix input")
    np.testing.assert_array_equal(general.gate_matrices[-1], _LOCAL_I)
    return pauli, general, controlled, depolarizing


def _check() -> None:
    pauli, general, controlled, depolarizing = _model_inputs()
    circuit = QuantumCircuit(_WIDTH)
    circuit.add_CNOT_gate(*_WIRES)
    vector = np.array([0.5, 0.5, 0.5j, 0, -0.5, 0, 0, 0])
    input_copy = vector.copy()
    after_gate = _embed(_LOCAL_CONTROLLED_X, _WIRES) @ vector
    weighted = tuple(zip(_COMPLETE_WEIGHTS, (*_PAULI_TERMS, _LOCAL_I), strict=True))
    controlled_z = ((1.0, _LOCAL_CONTROLLED_Z),)
    before = _compose(after_gate, weighted, controlled_z)
    after = _compose(after_gate, controlled_z, weighted)
    _require(not np.array_equal(before, after), "noncommuting placement is observable")
    probe = _embed(_X, (0,))
    print(f"raw order witness X0: {np.trace(probe @ before)} vs {np.trace(probe @ after)}")

    # Independent isotropic answer: local maximally mixed pair with spectator
    # marginal, not another sum of implementation-shaped Kraus terms.
    rho = np.outer(after_gate, after_gate.conj())
    spectator = np.einsum("abcarc->br", rho.reshape((2,) * (2 * _WIDTH)))
    isotropic = 0.75 * rho + 0.25 * _embed(spectator, (1,)) / 4
    depol_terms = tuple(np.kron(second, first) for first, second in product(_PAULIS, repeat=2))
    depol_weights = (49 / 64, *((1 / 64,) * 15))
    _require(tuple(depolarizing.prob_list) == depol_weights, "ordered full Pauli weights")
    np.testing.assert_array_equal(
        _compose(after_gate, tuple(zip(depol_weights, depol_terms, strict=True))), isotropic
    )

    pauli_payload = _branch_payload(_COMPLETE_WEIGHTS, (*_PAULI_TERMS, _LOCAL_I))
    general_payload = _branch_payload(_COMPLETE_WEIGHTS, (*_REAL_TERMS, _LOCAL_I))
    cz_payload = np.array([_LOCAL_CONTROLLED_Z])
    depol_payload = _branch_payload(depol_weights, depol_terms)
    for precision in ("f32", "f64"):
        for first, first_payload in ((pauli, pauli_payload), (general, general_payload)):
            for terms, payload, oracle in (
                ((first, controlled), (first_payload, cz_payload), before),
                ((controlled, first), (cz_payload, first_payload), after),
            ):
                model = NoiseModel(terms)
                _payload(circuit, model, precision, payload)
                _outputs(circuit, model, precision, vector, oracle)
        model = NoiseModel([depolarizing])
        _payload(circuit, model, precision, (depol_payload,))
        _outputs(circuit, model, precision, vector, isotropic)
    np.testing.assert_array_equal(vector, input_copy)
    print("10 CPU precision/model/order cases, 64 Pauli observables each plus ideal/stochastic")


def _check_basic() -> None:
    # Input has Y2=+1 and q0=1. An elided Identity selects noise on q2,
    # whereas the subsequent Y-basis rotation is noiseless.
    basis = QuantumCircuit(_WIDTH)
    basis.add_Identity_gate(2)
    readout = QuantumCircuit(_WIDTH, gates=basis.gates)
    readout.add_Sdag_gate(2)
    readout.add_H_gate(2)
    vector = np.zeros(2**_WIDTH, dtype=np.complex128)
    vector[[1, 5]] = (1, 1j)
    vector /= np.sqrt(2)
    before_readout = QuantumStateVector(_WIDTH, vector=vector, circuit=basis)
    at_readout = QuantumStateVector(_WIDTH, vector=vector, circuit=readout)
    labels = {"qubit_indices": (2,), "target_gates": ("Identity",)}
    for precision, tolerance in (("f32", 1e-5), ("f64", 1e-12)):
        kwargs = {"device": "cpu", "precision": precision}
        for make_noise, y in (
            (BitFlipNoise, 1 / 2),
            (PhaseFlipNoise, 1 / 2),
            (BitPhaseFlipNoise, 1 / 4),
            (DepolarizingNoise, 2 / 3),
        ):
            model = NoiseModel([make_noise(1 / 4, **labels)])
            estimate = create_density_matrix_estimator(model, **kwargs)
            ideal = create_density_matrix_ideal_state_sampler(model, **kwargs)
            stochastic = create_stochastic_vector_state_sampler(model, **kwargs, seed=812)
            _require(
                abs(estimate(pauli_label("Y2"), before_readout).value - y) < tolerance,
                f"analytic Y coefficient: {make_noise.__name__}",
            )
            weights = ideal(at_readout, 16)
            _require(set(weights) == {1, 5}, "spectator or target changed")
            np.testing.assert_allclose(
                [weights[1], weights[5]], [8 * (1 + y), 8 * (1 - y)], rtol=0, atol=16 * tolerance
            )
            counts = stochastic(at_readout, 16)
            _require(set(counts) <= {1, 5} and sum(counts.values()) == 16, "stochastic support")

        rejected = NoiseModel([BitFlipNoise(-1 / 4, **labels)])
        for sample in (
            create_density_matrix_ideal_state_sampler(rejected, **kwargs),
            create_stochastic_vector_state_sampler(rejected, **kwargs, seed=812),
        ):
            try:
                sample(at_readout, 16)
            except CircuitConversionError as exc:
                _require("invalid QURI noise parameters for BitFlipNoise" in str(exc), str(exc))
            else:
                raise AssertionError("invalid basic probability produced a public result")

    print("basic mixtures: 8 public CPU expectation/ideal/trajectory cases, 4 typed refusals")


if __name__ == "__main__":
    _check_public_factories()
    for package in ("quri-parts-core", "quri-parts-circuit", "quri-parts-rust"):
        _require(version(package) == "0.30.0", f"pinned source requires {package} 0.30.0")
    for module in (quri_parts_rust, _native):
        p = Path(module.__file__).resolve()
        print(f"{p.name} sha256={sha256(p.read_bytes()).hexdigest()}")
    for fn in (
        PauliNoise,
        ProbabilisticNoise,
        GeneralDepolarizingNoise,
        adapter._probabilistic_payload,
        adapter._pauli_payload,
    ):
        print(f"{fn.__module__}.{fn.__name__} sha256={sha256(getsource(fn).encode()).hexdigest()}")
    _check()
    _check_basic()
