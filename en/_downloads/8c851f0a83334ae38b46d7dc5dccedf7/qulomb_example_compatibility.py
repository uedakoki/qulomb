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
    ## QURI Parts gate conversion
    """)
    return


@app.cell
def _(mo):
    def _run():
        from quri_parts.circuit import QuantumCircuit, gates
        from qulomb_quri import create_vector_sampler

        circuit = QuantumCircuit(2)
        circuit.add_X_gate(0)
        circuit.add_gate(gates.MCX(1, [0]))
        sampler = create_vector_sampler(device="metal")
        print(sampler(circuit, 8))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


if __name__ == "__main__":
    app.run()
