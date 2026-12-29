(quickstart)=
# Quickstart

Install Qulomb and QURI Parts in a [virtual environment](install.md).

```sh
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6'
```

{download}`Download the marimo notebook <qulomb_example_quickstart.py>` · {ref}`How to run it <marimo>`

(first-circuit)=
## Measure a Bell pair

Sample the Bell state 1,000 times and compute the Z₀Z₁ expectation.

To [use a GPU](gpu.md), select the same device for the sampler and estimator.

```python
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import pauli_label
from quri_parts.core.sampling import Sampler
from quri_parts.core.state import GeneralCircuitQuantumState
from qulomb_quri import create_vector_estimator, create_vector_sampler

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)

sampler: Sampler = create_vector_sampler(device="cpu", seed=7)
print(sampler(circuit, 1000))

state = GeneralCircuitQuantumState(circuit.qubit_count, circuit)
with create_vector_estimator(device="cpu") as estimator:
    result = estimator(pauli_label("Z0 Z1"), state)
    print(round(result.value.real, 5))
```

```text
{0: 514, 3: 486}
1.0
```

The outcomes `00` (key 0) and `11` (key 3) are equally likely. Their counts sum to 1,000.

![Bell circuit and probabilities. H on qubit 0 followed by controlled X from 0 to 1 yields 50% each for 00 and 11.](../figures/bell.svg)

Both outcomes have Z₀Z₁ eigenvalue +1. The state vector estimate is independent of the shot count.

(use-your-circuit)=
## Use your own circuit

Replace `circuit` with a bound circuit and choose an operator that fits its width. For measurement gates, use the {ref}`shot runner <native-quri-shot-runner>`.

(next-steps)=
## Next steps

{ref}`Migrate from Qulacs <migrate-from-qulacs>` · [GPUs](gpu.md) · [QURI Parts](quri.md) · [VQE and noise](workflows.md)
