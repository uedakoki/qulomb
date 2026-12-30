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
        sampler = create_vector_sampler(device="cpu")
        print(sampler(circuit, 8))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


if __name__ == "__main__":
    app.run()
