# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["marimo==0.26.1", "qulomb[quri]==0.1.0a2", "quri-parts-core==0.28.0", "quri-parts-circuit==0.28.0", "quri-parts-rust==0.28.0", "matplotlib==3.11.2"]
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
    ## Follow the energy through eight VQE updates
    """)
    return


@app.cell
def _(mo):
    def _run():
        from contextlib import ExitStack
        from math import pi, sqrt

        import matplotlib.pyplot as plt
        from qulomb_quri import create_vector_estimator
        from quri_parts.circuit import LinearMappedParametricQuantumCircuit
        from quri_parts.core.estimator import create_general_estimator_from_estimator
        from quri_parts.core.estimator.gradient import create_parameter_shift_gradient_estimator
        from quri_parts.core.operator import Operator, pauli_label
        from quri_parts.core.state import ParametricCircuitQuantumState

        circuit = LinearMappedParametricQuantumCircuit(1)
        angle = circuit.add_parameter("theta")
        circuit.add_ParametricRY_gate(0, angle)
        state = ParametricCircuitQuantumState(1, circuit)
        hamiltonian = Operator({pauli_label("Z0"): 1, pauli_label("X0"): 0.5})
        theta = pi / 4
        with create_vector_estimator(device="metal", precision="f32") as base:
            energy = create_general_estimator_from_estimator(base)
            gradient = create_parameter_shift_gradient_estimator(energy.concurrent_parametric_estimator)
            energies = [energy(hamiltonian, state, [theta]).value.real]
            for _ in range(8):
                theta -= 0.4 * gradient(hamiltonian, state, [theta]).values[0].real
                energies.append(energy(hamiltonian, state, [theta]).value.real)
        print(f"{energies[0]:.6f}")
        print(f"{energies[-1]:.6f}")

        with ExitStack() as stack:
            fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
            stack.callback(plt.close, fig)
            steps = range(len(energies))
            ax.plot(steps, energies, "o-", color="#576c00", label="VQE")
            ax.axhline(-sqrt(1.25), ls="--", color="#a23f13", label="Exact minimum")
            ax.set(xlabel="Updates", ylabel="Energy", xticks=steps)
            ax.legend()
            fig.savefig("vqe.svg")

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    mo.vstack([_text, mo.image("vqe.svg")])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Compare a finite sample with the density matrix
    """)
    return


@app.cell
def _(mo):
    def _run():
        from contextlib import ExitStack

        import matplotlib.pyplot as plt
        from qulomb_quri import create_density_matrix_estimator, create_stochastic_vector_sampler
        from quri_parts.circuit import QuantumCircuit
        from quri_parts.circuit.noise import BitFlipNoise, NoiseModel
        from quri_parts.core.operator import pauli_label
        from quri_parts.core.state import GeneralCircuitQuantumState

        circuit = QuantumCircuit(1)
        circuit.add_X_gate(0)
        state = GeneralCircuitQuantumState(1, circuit)
        model = NoiseModel([BitFlipNoise(0.25)])
        estimate = create_density_matrix_estimator(model, device="metal")
        z = estimate(pauli_label("Z0"), state).value.real
        shots = 128
        counts = create_stochastic_vector_sampler(model, device="metal", seed=7)(circuit, shots)
        sample = [counts.get(i, 0) / shots for i in (0, 1)]
        print(z)
        print(sample[0] - sample[1])

        probabilities = [(1 + z) / 2, (1 - z) / 2]
        with ExitStack() as stack:
            fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
            stack.callback(plt.close, fig)
            ax.bar([-0.2, 0.8], probabilities, width=0.4, color="#576c00", label="Density matrix")
            bars = ax.bar([0.2, 1.2], sample, width=0.4, color="#a23f13", label=f"{shots} shots")
            ax.bar_label(bars, labels=[f"{counts.get(i, 0)}/{shots}" for i in (0, 1)], padding=3)
            ax.set(xticks=[0, 1], xlabel="Outcome", ylabel="Probability", ylim=(0, 1))
            ax.legend(loc="upper left")
            fig.savefig("noise.svg")

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    mo.vstack([_text, mo.image("noise.svg")])
    return


if __name__ == "__main__":
    app.run()
