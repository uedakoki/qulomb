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
    ## Sample a Bell state and compute an expectation value
    """)
    return


@app.cell
def _(mo):
    def _run():
        from quri_parts.circuit import QuantumCircuit
        from quri_parts.core.operator import pauli_label
        from quri_parts.core.sampling import Sampler
        from quri_parts.core.state import GeneralCircuitQuantumState
        from qulomb_quri import create_vector_estimator, create_vector_sampler

        circuit = QuantumCircuit(2)
        circuit.add_H_gate(0)
        circuit.add_CNOT_gate(0, 1)

        sampler: Sampler = create_vector_sampler(device="metal", seed=7)
        print(sampler(circuit, 1000))

        state = GeneralCircuitQuantumState(circuit.qubit_count, circuit)
        with create_vector_estimator(device="metal") as estimator:
            result = estimator(pauli_label("Z0 Z1"), state)
            print(round(result.value.real, 5))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


if __name__ == "__main__":
    app.run()
