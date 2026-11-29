"""Compose QURI Parts estimator helpers with Qulomb."""

import argparse
import json
from math import cos, isfinite, sin
from time import perf_counter
from typing import Any, cast

import numpy as np
from qulomb_quri import create_vector_estimator
from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.core.estimator import create_general_estimator_from_estimator
from quri_parts.core.estimator.gradient import (
    create_numerical_gradient_estimator,
    create_parameter_shift_gradient_estimator,
)
from quri_parts.core.estimator.hessian import create_parameter_shift_hessian_estimator
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricCircuitQuantumState,
)


def main(device: str = "cpu", precision: str = "f32") -> dict[str, Any]:
    """Run QURI's general, gradient, and Hessian helpers on one circuit."""
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    zero_circuit = QuantumCircuit(1)
    zero_state = GeneralCircuitQuantumState(1, zero_circuit)
    one_circuit = QuantumCircuit(1)
    one_circuit.add_X_gate(0)
    one_state = GeneralCircuitQuantumState(1, one_circuit)

    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    parametric_state = ParametricCircuitQuantumState(1, parametric_circuit)

    x_operator = pauli_label("X0")
    z_operator = pauli_label("Z0")
    parameter = np.pi / 4
    params = [parameter]
    tolerance = 1e-5 if precision == "f32" else 1e-12
    derivative_tolerance = 1e-4 if precision == "f32" else 1e-8
    numerical_delta = 1e-2 if precision == "f32" else 1e-4

    with create_vector_estimator(device=device, precision=precision) as estimator:
        general_estimator = create_general_estimator_from_estimator(cast(Any, estimator))

        normal = general_estimator(x_operator, state)
        parametric = general_estimator(z_operator, parametric_state, params)
        single_operator_multiple_states = list(
            general_estimator(z_operator, [zero_state, one_state, state])
        )
        concurrent = list(general_estimator([x_operator, z_operator], state))
        multiple_operators_multiple_states = list(
            general_estimator([z_operator, x_operator], [one_state, state])
        )
        concurrent_parametric = list(
            general_estimator(z_operator, parametric_state, [[0.0], [np.pi]])
        )

        parametric_estimator = general_estimator.concurrent_parametric_estimator
        parameter_shift_gradient = create_parameter_shift_gradient_estimator(parametric_estimator)(
            z_operator, parametric_state, params
        )
        numerical_gradient = create_numerical_gradient_estimator(
            parametric_estimator, delta=numerical_delta
        )(z_operator, parametric_state, params)
        parameter_shift_hessian = create_parameter_shift_hessian_estimator(parametric_estimator)(
            z_operator, parametric_state, params
        )

        expected_value = np.cos(parameter)
        expected_gradient = -np.sin(parameter)
        np.testing.assert_allclose(normal.value, 1.0, atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(parametric.value, expected_value, atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(
            [estimate.value for estimate in single_operator_multiple_states],
            [1.0, -1.0, 0.0],
            atol=tolerance,
            rtol=tolerance,
        )
        np.testing.assert_allclose(
            [estimate.value for estimate in concurrent],
            [1.0, 0.0],
            atol=tolerance,
            rtol=tolerance,
        )
        np.testing.assert_allclose(
            [estimate.value for estimate in multiple_operators_multiple_states],
            [-1.0, 1.0],
            atol=tolerance,
            rtol=tolerance,
        )
        np.testing.assert_allclose(
            [estimate.value for estimate in concurrent_parametric],
            [1.0, -1.0],
            atol=tolerance,
            rtol=tolerance,
        )
        np.testing.assert_allclose(
            parameter_shift_gradient.values,
            [expected_gradient],
            atol=derivative_tolerance,
            rtol=derivative_tolerance,
        )
        np.testing.assert_allclose(
            numerical_gradient.values,
            [expected_gradient],
            atol=derivative_tolerance,
            rtol=derivative_tolerance,
        )
        np.testing.assert_allclose(
            parameter_shift_hessian.values,
            [[-expected_value]],
            atol=derivative_tolerance,
            rtol=derivative_tolerance,
        )

        values = {
            "normal": normal.value,
            "parametric": parametric.value,
            "single_operator_multiple_states": tuple(
                estimate.value for estimate in single_operator_multiple_states
            ),
            "concurrent": tuple(estimate.value for estimate in concurrent),
            "multiple_operators_multiple_states": tuple(
                estimate.value for estimate in multiple_operators_multiple_states
            ),
            "concurrent_parametric": tuple(estimate.value for estimate in concurrent_parametric),
            "parameter_shift_gradient": tuple(parameter_shift_gradient.values),
            "numerical_gradient": tuple(numerical_gradient.values),
            "parameter_shift_hessian": tuple(tuple(row) for row in parameter_shift_hessian.values),
        }

    print(f"QURI estimator helpers on CQS and parametric CQS ({device}, {precision})")
    print(f"normal: {values['normal'].real:+.6f}")
    print(f"parametric: {values['parametric'].real:+.6f}")
    print(
        "single-operator/multiple-states: "
        + ", ".join(f"{value.real:+.6f}" for value in values["single_operator_multiple_states"])
    )
    print(
        "multiple-operators/single-state: "
        + ", ".join(f"{value.real:+.6f}" for value in values["concurrent"])
    )
    print(
        "multiple-operators/multiple-states: "
        + ", ".join(f"{value.real:+.6f}" for value in values["multiple_operators_multiple_states"])
    )
    print(
        "concurrent-parametric: "
        + ", ".join(f"{value.real:+.6f}" for value in values["concurrent_parametric"])
    )
    print(f"parameter-shift gradient: {values['parameter_shift_gradient'][0].real:+.6f}")
    print(f"numerical gradient: {values['numerical_gradient'][0].real:+.6f}")
    print(f"parameter-shift Hessian: {values['parameter_shift_hessian'][0][0].real:+.6f}")
    return values


def run_vqe(
    device: str = "cpu",
    precision: str = "f64",
    *,
    iterations: int = 8,
    measured_runs: int = 3,
    initial_theta: float = np.pi / 4,
    learning_rate: float = 0.4,
) -> dict[str, Any]:
    """Minimize <Z + 0.5 X> with QURI's parameter-shift gradient.

    Warmup includes circuit construction, estimator creation, and one complete
    energy/gradient call. Each timed repeat starts from the same angle and
    includes binding, conversion, preparation, execution, and result readback.
    """
    if iterations < 1 or measured_runs < 1:
        raise ValueError("iterations and measured_runs must be positive")
    if not isfinite(initial_theta) or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("initial_theta must be finite and learning_rate finite and positive")

    start = perf_counter()
    circuit = LinearMappedParametricQuantumCircuit(1)
    theta = circuit.add_parameter("theta")
    circuit.add_ParametricRY_gate(0, theta)
    state = ParametricCircuitQuantumState(1, circuit)
    hamiltonian = Operator({pauli_label("Z0"): 1.0, pauli_label("X0"): 0.5})
    tolerance = 1e-5 if precision == "f32" else 1e-12

    with create_vector_estimator(device=device, precision=precision) as estimator:
        general = create_general_estimator_from_estimator(cast(Any, estimator))
        gradient = create_parameter_shift_gradient_estimator(
            general.concurrent_parametric_estimator
        )

        def evaluate(angle: float) -> tuple[float, float]:
            energy = general(hamiltonian, state, [angle]).value
            derivative = gradient(hamiltonian, state, [angle]).values[0]
            return float(energy.real), float(derivative.real)

        evaluate(initial_theta)
        warmup_seconds = perf_counter() - start
        runs = []
        for _ in range(measured_runs):
            angle = initial_theta
            history = []
            start = perf_counter()
            for step in range(iterations + 1):
                energy, derivative = evaluate(angle)
                history.append({"theta": angle, "energy": energy, "gradient": derivative})
                if step < iterations:
                    angle -= learning_rate * derivative
            elapsed = perf_counter() - start
            # Check the full update path against an independent analytic f64 reference.
            reference_angle = initial_theta
            for step, row in enumerate(history):
                reference_energy = cos(reference_angle) + 0.5 * sin(reference_angle)
                reference_gradient = -sin(reference_angle) + 0.5 * cos(reference_angle)
                np.testing.assert_allclose(
                    [row["theta"], row["energy"], row["gradient"]],
                    [reference_angle, reference_energy, reference_gradient],
                    atol=tolerance,
                    rtol=0,
                )
                if step < iterations:
                    reference_angle -= learning_rate * reference_gradient
            runs.append({"seconds": elapsed, "history": history})

    return {
        "device": device,
        "precision": precision,
        "qubits": 1,
        "hamiltonian": "Z0 + 0.5 X0",
        "initial_theta": initial_theta,
        "learning_rate": learning_rate,
        "iterations": iterations,
        "tolerance": tolerance,
        "warmup_seconds": warmup_seconds,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vqe", action="store_true", help="run the repeated optimization example")
    parser.add_argument("--device", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f32")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--measured-runs", type=int, default=3)
    args = parser.parse_args()
    if args.vqe:
        print(
            json.dumps(
                run_vqe(
                    args.device,
                    args.precision,
                    iterations=args.iterations,
                    measured_runs=args.measured_runs,
                ),
                indent=2,
            )
        )
    else:
        main(args.device, args.precision)
