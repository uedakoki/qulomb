(small-apple-silicon-research-workflows)=
# VQE and noise examples

Compare single-qubit results on the CPU with analytical values.

{download}`Download the marimo notebook <qulomb_example_workflows.py>` · {ref}`How to run it <marimo>`

```sh
uvx --python 3.13 marimo edit --sandbox uv qulomb_example_workflows.py
```

For Python scripts, install these packages in a [virtual environment](install.md).

```sh
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6' matplotlib
```

Each example overwrites `vqe.svg` or `noise.svg` in the working directory.

(repeated-vqe)=
## Energy minimization with VQE

For `Z0 + 0.5 X0`, the energy is `cos(theta) + 0.5 sin(theta)`. Start at π/4 and update the angle using parameter-shift gradients.

```python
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
with create_vector_estimator(device="cpu", precision="f32") as base:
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
```

```text
1.060660
-1.050890
```

![Energy falls from 1.060660 to −1.050890 over eight VQE updates.](../figures/vqe.svg)

After eight updates, the energy is −1.050890, about 0.067 above the exact minimum `-sqrt(1.25)`.

(noise-sampling-versus-density)=
## Compare a finite sample with the density matrix

Flipping state `1` with probability 0.25 gives a Z expectation of `0.25 − 0.75 = −0.5`. Compare it with the mean of 128 shots.

```python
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
estimate = create_density_matrix_estimator(model, device="cpu")
z = estimate(pauli_label("Z0"), state).value.real
shots = 128
counts = create_stochastic_vector_sampler(model, device="cpu", seed=7)(circuit, shots)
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
```

```text
-0.5
-0.5625
```

![Outcomes 0 and 1 have probabilities 25% and 75%. The sample has 28 and 100 hits in 128 shots.](../figures/noise.svg)

The standard error is about 0.077. For noise at measurement time, see {ref}`readout noise <measurement-noise>`.

(memory-estimates-and-scope-limits)=
## Memory requirements

| `f32` | n qubits | 15 qubits |
| --- | --- | --- |
| State vector | 8 × 2ⁿ bytes | 256 KiB |
| Density matrix | 8 × 4ⁿ bytes | 8 GiB |

`f64` doubles these sizes. Allow additional memory for workspace.

(reproduce-with-an-installed-wheel)=
## Compare with GPU results

After [setting up your GPU](gpu.md), change `device` in each example to `"metal"`, `"cuda"` or `"vulkan"`. Use the same precision for the CPU and GPU.

[Molecular benchmarks](benchmarks.md)
