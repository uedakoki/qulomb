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
    ## Sample a Bell state on a GPU
    """)
    return


@app.cell
def _(mo):
    def _run():
        import os
        import sys

        from quri_parts.circuit import QuantumCircuit
        from qulomb_quri import create_vector_sampler

        device = "metal" if sys.platform == "darwin" else "cuda"
        if sys.platform == "linux" and os.environ.get("QULOMB_VULKAN_ADAPTER"):
            device = "vulkan"

        circuit = QuantumCircuit(2)
        circuit.add_H_gate(0)
        circuit.add_CNOT_gate(0, 1)

        sampler = create_vector_sampler(device=device, seed=7)
        counts = sampler(circuit, 1000)
        print(counts)

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


if __name__ == "__main__":
    app.run()
