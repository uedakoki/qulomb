# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["marimo==0.26.1", "qulomb[quri]==0.1.0a2", "quri-parts-core==0.28.0", "quri-parts-circuit==0.28.0", "quri-parts-rust==0.28.0"]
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
        sample = create_vector_sampler(device="metal", seed=7)(circuit, 9)
        ideal = create_vector_ideal_sampler(device="metal")(circuit, 9)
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
        runner = create_shot_runner(device="metal")
        print(runner(circuit, 8, seed=7).classical_counts)

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Estimate a Pauli observable or bind parameters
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
        with create_vector_estimator(device="metal") as estimate:
            print(round(estimate(pauli_label("Z0 Z1"), state).value.real, 5))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Check which qubits MeasurementNoise affects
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
            density = create_density_matrix_sampler(model, device="metal", seed=7)
            vector = create_stochastic_vector_sampler(model, device="metal", seed=7)
            print(targets, density(circuit, 8), vector(circuit, 8))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


if __name__ == "__main__":
    app.run()
