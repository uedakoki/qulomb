(quri-parts)=
# Use Qulomb as a QURI Parts backend

[Quickstart](quickstart.md) · {ref}`Migrate from Qulacs <migrate-from-qulacs>` · [Support tables](compatibility.md)

{download}`Download the marimo notebook <qulomb_example_quri.py>` · {ref}`How to run it <marimo>`

| Goal | API | Return value |
| --- | --- | --- |
| Sample basis states | {py:obj}`Standard sampler <qulomb_quri.create_vector_sampler>` | Integer counts per basis state |
| Calculate expected counts | {py:obj}`Ideal sampler <qulomb_quri.create_vector_ideal_sampler>` | Probability × shots, possibly fractional |
| Read classical registers | {py:obj}`Native shot runner <qulomb_quri.create_shot_runner>` | Final classical counts after explicit measurements |
| Compute a Pauli expectation value | {py:obj}`Estimator <qulomb_quri.create_vector_estimator>` | An `ExactEstimate` with the expectation in `.value` |

(migrate-from-qulacs)=
## Migrating from quri-parts-qulacs

Keep the circuit, state and operator. Replace the sampler and estimator.

```diff
 from quri_parts.circuit import QuantumCircuit
 from quri_parts.core.operator import pauli_label
 from quri_parts.core.state import GeneralCircuitQuantumState
-from quri_parts.qulacs.estimator import create_qulacs_vector_estimator
-from quri_parts.qulacs.sampler import create_qulacs_vector_sampler
+from qulomb_quri import create_vector_estimator, create_vector_sampler

 circuit = QuantumCircuit(2)
 circuit.add_H_gate(0)
 circuit.add_CNOT_gate(0, 1)
 state = GeneralCircuitQuantumState(2, circuit)
 operator = pauli_label("Z0 Z1")

-sampler = create_qulacs_vector_sampler(random_seed=7)
+sampler = create_vector_sampler(device="cpu", seed=7)
 counts = sampler(circuit, 1000)

-estimator = create_qulacs_vector_estimator()
-result = estimator(operator, state)
+with create_vector_estimator(device="cpu") as estimator:
+    result = estimator(operator, state)

 print(counts)
 print(round(result.value.real, 5))
```

Counts can differ across backends even with the same seed.

Reuse the estimator inside `with`. It releases the state on exit.

(standard-and-ideal)=
## Compare sampled counts with ideal weights

```python
from qulomb_quri import create_vector_ideal_sampler, create_vector_sampler
from quri_parts.circuit import QuantumCircuit

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)
sample = create_vector_sampler(device="cpu", seed=7)(circuit, 9)
ideal = create_vector_ideal_sampler(device="cpu")(circuit, 9)
print(sum(sample.values()), set(sample) <= {0, 3})
print([round(ideal[k], 5) for k in (0, 3)])
```

```text
9 True
[4.5, 4.5]
```

The standard sampler counts nine draws. The ideal sampler returns 4.5 expected counts each for `00` and `11`. Both return `{}` for zero shots.

To replay the random sequence, recreate the sampler with the same seed and repeat the calls in order.

On CUDA and Vulkan, standard and ideal samplers compute probabilities at the requested precision. They transfer the probability vector to the host for random draws or weighting.

(batch-sampling)=
## Sample several circuits in one call

```python
from quri_parts.circuit import QuantumCircuit
from qulomb_quri import create_concurrent_vector_sampler

zero = QuantumCircuit(1)
one = QuantumCircuit(1)
one.add_X_gate(0)
sample = create_concurrent_vector_sampler(device="cpu", seed=7)
print(sample([(zero, 4), (one, 8)]))
```

```text
[{0: 4}, {1: 8}]
```

Circuit and shot-count pairs run in input order. Empty input returns `[]`.

(native-quri-shot-runner)=
## Run a circuit with measurements

Use `create_shot_runner` for circuits containing `Measurement`.

```python
from qulomb_quri import create_shot_runner
from quri_parts.circuit import QuantumCircuit

circuit = QuantumCircuit(1, 2)
circuit.add_X_gate(0)
circuit.measure(0, 1)
runner = create_shot_runner(device="cpu")
print(runner(circuit, 8, seed=7).classical_counts)
```

```text
{2: 8}
```

Writing to classical bit 1 gives the `classical_counts` key `10` (integer 2). See {ref}`bit order <bit-order>`.

(parametric-and-sampling-helpers)=
## Compute a Pauli expectation value

```python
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
```

```text
1.0
```

`.value` is the expectation. `.error` measures statistical uncertainty and excludes rounding error.

The estimator reuses the computed state for the same object. Pass a new object after changing amplitudes.

(bind-parameters)=
## Bind circuit parameters

Pass the circuit and finite real values in registration order to {py:obj}`convert_parametric_circuit <qulomb_quri.convert_parametric_circuit>` to obtain a fixed circuit.

(state-evaluation-overlap-and-noise)=
## State vectors, overlap and noise

- {py:obj}`evaluate_state_to_vector <qulomb_quri.evaluate_state_to_vector>` returns the state vector after circuit execution.
- {py:obj}`create_vector_overlap_estimator <qulomb_quri.create_vector_overlap_estimator>` computes the squared magnitude of the inner product of two equal-width states.
- Use a density matrix for {py:obj}`expectations <qulomb_quri.create_density_matrix_estimator>` or {py:obj}`counts <qulomb_quri.create_density_matrix_sampler>`. {py:obj}`Stochastic trajectories <qulomb_quri.create_stochastic_vector_sampler>` draw noise per shot.

(measurement-noise)=
## MeasurementNoise targets

The selected bits always flip at readout. Each row shows the selection, density matrix counts and trajectory counts.

```python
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
```

```text
[0] {1: 8} {1: 8}
[1] {2: 8} {2: 8}
[] {3: 8} {3: 8}
```

An empty list `[]` selects all qubits.

(quri-jobs)=
## Circuit conversion and synchronous jobs

Append gates with `convert_gate` and convert back to QURI Parts with `circuit_from_qulomb`. The job is complete when `sample` returns.

Converting a fixed circuit with `circuit_from_qulomb` and back with `convert_circuit` preserves both register sizes, including unused classical bits. If the input has no `cbit_count` attribute, `convert_circuit` defaults to zero classical bits.

```python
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
```

```text
{5: 10}
```

(reuse-circuits)=
## Reuse a circuit

Reuse the circuit returned by `compile_circuit`. `get_marginal_probability` sums probabilities matching the specified bits.

```python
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
```

```text
{2: 10}
-1.0
1.0
```

For parametric circuits, use `plan = compile_parametric_circuit(circuit)`.
`plan.bind(values)` returns a Qulomb circuit. `plan.bind_parameters(values)` returns a fixed QURI Parts circuit.

(general-samplers)=
## General samplers for circuits and states

Pass a `NoiseModel` as the first argument for density matrices and stochastic trajectories.

| Method | Standard | Ideal |
| --- | --- | --- |
| State vector | `create_general_vector_sampler` | `create_general_vector_ideal_sampler` |
| Density matrix | `create_general_density_matrix_sampler` | `create_general_density_matrix_ideal_sampler` |
| Stochastic trajectory | `create_general_stochastic_vector_sampler` | None |

For batch estimation, `create_concurrent_vector_estimator` pairs operators and states by position and broadcasts a single input across the batch.

For QURI VM, pass a `qulomb_quri.vm.QulombSimulator` instance as `logical_circuit_simulator` to `VM`.

(small-research-workflows)=
## Examples

{ref}`Noise <noise-sampling-versus-density>` · {ref}`VQE <repeated-vqe>` · [Molecular benchmarks](benchmarks.md)

(known-limitations)=
## Input and device limits

General estimators and derivative helpers require circuit states. Use the base estimator for `QuantumStateVector`. See {ref}`device limits <device-support>`.
