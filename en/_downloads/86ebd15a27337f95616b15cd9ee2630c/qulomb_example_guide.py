# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["marimo==0.26.1", "qulomb==0.1.0a2"]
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
    # Use Qulomb’s Python API directly
    """)
    return


@app.cell
def _(mo):
    def _run():
        from qulomb import CircuitBuilder, Simulator

        circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
        state = Simulator(device="metal").run(circuit)
        print([round(float(p), 5) for p in state.probabilities()])

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Measure qubits and count shots
    """)
    return


@app.cell
def _(mo):
    def _run():
        from qulomb import CircuitBuilder, Simulator

        builder = CircuitBuilder(2, n_clbits=2).h(0).cnot(0, 1)
        circuit = builder.measure([0, 1], [0, 1]).build()
        counts = Simulator(device="metal").run_shots(circuit, shots=1000, seed=7)
        print(counts.get(0, 0), counts.get(3, 0))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    def _run():
        from qulomb import CircuitBuilder, Simulator

        builder = CircuitBuilder(2, n_clbits=2)
        circuit = builder.x(0).measure([0, 1], [1, 0]).build()
        print(Simulator(device="metal").run_shots(circuit, shots=8, seed=7))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


@app.cell
def _(mo):
    mo.md("""
    ## Choose precision and the initial state
    """)
    return


@app.cell
def _(mo):
    def _run():
        import numpy as np
        from qulomb import CircuitBuilder, Simulator

        initial = np.array([0, 1, 0, 0], dtype=np.complex64)
        circuit = CircuitBuilder(2).x(1).build()
        sim = Simulator(device="metal", precision="f32")
        state = sim.run(circuit, initial_state=initial)
        print(int(state.probabilities().argmax()))

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    _text
    return


if __name__ == "__main__":
    app.run()
