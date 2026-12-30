# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["marimo", "qulomb[quri]", "numpy<2.6"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    ## Compare sampled counts with ideal weights
    """)
    return


@app.cell
def _(mo):
    def _run():
        from qulomb_quri import create_vector_ideal_sampler, create_vector_sampler
        from quri_parts.circuit import QuantumCircuit

        circuit = QuantumCircuit(2)
        circuit.add_H_gate(0)
        circuit.add_CNOT_gate(0, 1)
        sample = create_vector_sampler(device="cpu", seed=7)(circuit, 9)
        ideal = create_vector_ideal_sampler(device="cpu")(circuit, 9)
        print(sum(sample.values()), set(sample) <= {0, 3})
        print([round(ideal[k], 5) for k in (0, 3)])

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Sample several circuits in one call
    """)
    return


@app.cell
def _(mo):
    def _run():
        from quri_parts.circuit import QuantumCircuit
        from qulomb_quri import create_concurrent_vector_sampler

        zero = QuantumCircuit(1)
        one = QuantumCircuit(1)
        one.add_X_gate(0)
        sample = create_concurrent_vector_sampler(device="cpu", seed=7)
        print(sample([(zero, 4), (one, 8)]))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Run a circuit with measurements
    """)
    return


@app.cell
def _(mo):
    def _run():
        from qulomb_quri import create_shot_runner
        from quri_parts.circuit import QuantumCircuit

        circuit = QuantumCircuit(1, 2)
        circuit.add_X_gate(0)
        circuit.measure(0, 1)
        runner = create_shot_runner(device="cpu")
        print(runner(circuit, 8, seed=7).classical_counts)

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Compute a Pauli expectation value
    """)
    return


@app.cell
def _(mo):
    def _run():
        from qulomb_quri import create_vector_estimator
        from quri_parts.circuit import QuantumCircuit
        from quri_parts.core.operator import pauli_label
        from quri_parts.core.state import GeneralCircuitQuantumState

        circuit = QuantumCircuit(2)
        circuit.add_H_gate(0)
        circuit.add_CNOT_gate(0, 1)
        state = GeneralCircuitQuantumState(2, circuit)
        with create_vector_estimator(device="cpu") as estimate:
            print(round(estimate(pauli_label("Z0 Z1"), state).value.real, 5))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## MeasurementNoise targets
    """)
    return


@app.cell
def _(mo):
    def _run():
        from qulomb_quri import create_density_matrix_sampler, create_stochastic_vector_sampler
        from quri_parts.circuit import QuantumCircuit
        from quri_parts.circuit.noise import BitFlipNoise, MeasurementNoise, NoiseModel

        circuit = QuantumCircuit(2)
        for targets in ([0], [1], []):
            noise = MeasurementNoise([BitFlipNoise(1.0)], qubit_indices=targets)
            model = NoiseModel([noise])
            density = create_density_matrix_sampler(model, device="cpu", seed=7)
            vector = create_stochastic_vector_sampler(model, device="cpu", seed=7)
            print(targets, density(circuit, 8), vector(circuit, 8))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Circuit conversion and synchronous jobs
    """)
    return


@app.cell
def _(mo):
    def _run():
        from quri_parts.circuit import CNOT, X
        from qulomb import CircuitBuilder
        from qulomb_quri import QulombSamplingBackend, circuit_from_qulomb, convert_gate

        builder = CircuitBuilder(3)
        convert_gate(X(0), builder)
        convert_gate(CNOT(0, 2), builder)
        circuit = circuit_from_qulomb(builder.build())
        backend = QulombSamplingBackend(device="cpu", seed=7)
        job = backend.sample(circuit, 10)
        print(dict(job.result().counts))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Reuse a circuit
    """)
    return


@app.cell
def _(mo):
    def _run():
        from quri_parts.circuit import QuantumCircuit
        from quri_parts.core.operator import pauli_label
        from quri_parts.core.state import GeneralCircuitQuantumState
        from qulomb_quri import (
            compile_circuit,
            create_general_vector_estimator,
            create_general_vector_sampler,
            get_marginal_probability,
            run_circuit,
        )

        circuit = QuantumCircuit(2)
        circuit.add_X_gate(1)
        fixed = compile_circuit(circuit)
        state = GeneralCircuitQuantumState(2, fixed)
        sample = create_general_vector_sampler(device="cpu", seed=7)
        print(sample(fixed, 10))
        with create_general_vector_estimator(device="cpu") as estimate:
            print(estimate(pauli_label("Z1"), state).value.real)
        vector = run_circuit(fixed, [1, 0, 0, 0], device="cpu")
        print(get_marginal_probability(vector, {1: 1}))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


if __name__ == "__main__":
    app.run()
