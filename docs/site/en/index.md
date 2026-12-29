(start-here)=
# Qulomb

Qulomb is a quantum circuit simulator for sampling and estimating expectation values with [QURI Parts](https://quri-sdk.qunasys.com/docs/tutorials/quri-parts/).
Qulomb’s compute kernels, implemented with [CubeCL](https://burn.dev/books/cubecl/), run on CPUs, Apple Silicon (Metal) and Linux GPUs (CUDA and Vulkan).

```{container} start-links
[Quickstart](quickstart.md) [Installation](install.md) [Python API](api/index.md) [Support tables](compatibility.md) [Find a guide](#choose-api)
```

(install-command)=
Install Qulomb with QURI Parts in a [virtual environment](install.md).

```sh
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6'
```

{download}`Download the marimo notebook <qulomb_example_index.py>` · {ref}`How to run it <marimo>`

This example runs on the CPU. To [run on a GPU](gpu.md), select the device explicitly.

(sample-circuit)=
```python
from quri_parts.circuit import QuantumCircuit
from qulomb_quri import create_vector_sampler

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)

sampler = create_vector_sampler(device="cpu", seed=7)
counts = sampler(circuit, 1000)
print(counts)
```

```text
{0: 514, 3: 486}
```

The Bell state gives `00` (key 0) and `11` (key 3) with equal probability.

(choose-api)=
## Find a guide

- {ref}`Migrate from quri-parts-qulacs <migrate-from-qulacs>`
- {ref}`Set up a GPU (Metal, CUDA or Vulkan) <gpu-execution>`
- {ref}`Check precision by device <device-support>`
- {ref}`Check supported QURI Parts gates <quri-conversion>`
- {ref}`Sample outcomes or compute expected counts <standard-and-ideal>`
- {ref}`Compute a Pauli expectation value <parametric-and-sampling-helpers>`
- {ref}`Measure during a circuit and read classical bits <native-quri-shot-runner>`
- {ref}`Retrieve a statevector or compute an overlap <state-evaluation-overlap-and-noise>`
- [Optimize parameters or study noise](workflows.md)
- [Build a circuit without QURI Parts](guide.md)
- [Compare molecular calculation times](benchmarks.md)

[GitHub](https://github.com/uedakoki/qulomb) · [Report an issue](https://github.com/uedakoki/qulomb/issues)

```{toctree}
:hidden:
:caption: Get started

Quickstart <quickstart>
Installation <install>
```

```{toctree}
:hidden:
:caption: Guides

QURI Parts <quri>
GPU execution <gpu>
VQE and noise <workflows>
Use Qulomb directly <guide>
```

```{toctree}
:hidden:
:caption: Reference

Python API <api/index>
Support tables <compatibility>
Benchmarks <benchmarks>
```
