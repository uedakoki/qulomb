# Qulomb

English | [日本語](https://github.com/uedakoki/qulomb/blob/main/README.ja.md)

Documentation · <https://uedakoki.github.io/qulomb/en/>

Qulomb is a pre-alpha quantum circuit simulator for [QURI Parts](https://github.com/QunaSys/quri-parts).
Pass QURI Parts circuits and states to the samplers and estimators in `qulomb_quri`.
Qulomb uses [CubeCL](https://github.com/tracel-ai/cubecl) to run on CPUs, Apple Silicon GPUs (Metal), and Linux GPUs (CUDA and Vulkan).

## Installation

[Qulomb](https://pypi.org/project/qulomb/) supports CPython 3.12 and 3.13.
Wheels support CPU and Metal on Apple Silicon (macOS 27.0+) and CPU on Linux x86_64 (glibc 2.28+).
On Linux, [CUDA and Vulkan](https://uedakoki.github.io/qulomb/en/gpu.html#linux-gpu) require wheels from 0.1.0a4 onward or a source build with the corresponding features.
CPU, CUDA and Vulkan support `f32` and `f64`. Metal supports `f32`.

```sh
uv venv --python 3.13
. .venv/bin/activate
uv pip install 'qulomb[quri]' 'numpy<2.6'
```

With NumPy 2.6, uv may select an older Numba release that does not support Python 3.12 or 3.13.
For pip, use `python -m pip install 'qulomb[quri]' 'numpy<2.6'`.

For standalone use without QURI Parts, run `uv pip install qulomb`.

## Run a QURI Parts circuit

This example runs on the CPU. To [run on a GPU](https://uedakoki.github.io/qulomb/en/gpu.html), change `device`.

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

This run sampled a Bell state 1,000 times, giving 514 counts for `00` (key 0) and 486 for `11` (key 3). Counts can differ across devices even with the same seed.
You can pass your own QURI Parts circuit to `sampler` with all parameters bound and no measurement gates.

See the [user guide](https://uedakoki.github.io/qulomb/en/quri.html) for expectation values, circuits with measurements, and noise models.

- [Device and QURI Parts support](https://uedakoki.github.io/qulomb/en/compatibility.html)
- [Migrating from quri-parts-qulacs](https://uedakoki.github.io/qulomb/en/quri.html#migrate-from-qulacs)
- [Python API reference](https://uedakoki.github.io/qulomb/en/api/index.html)
- [QURI Parts gate catalog](https://uedakoki.github.io/qulomb/en/compatibility.html#quri-conversion)
- [Reproducible Apple Silicon VQE and noise workflows](https://uedakoki.github.io/qulomb/en/workflows.html)

## Benchmarks

### MacBook Air M4

| ![MacBook Air M4 · Hydrogen chain energy calculation time in seconds](https://raw.githubusercontent.com/uedakoki/qulomb/main/docs/site/figures/hydrogen.svg) | ![Hydrogen chain runtime relative to Metal f32](https://raw.githubusercontent.com/uedakoki/qulomb/main/docs/site/figures/hydrogen-relative.svg) |
| :---: | :---: |

### GeForce RTX 4070 SUPER / Ryzen 9 7900X3D

| ![Linux f64 · Hydrogen chain energy calculation time in seconds](https://raw.githubusercontent.com/uedakoki/qulomb/main/docs/site/figures/cuda-hydrogen.svg) | ![Hydrogen chain runtime relative to CUDA f64](https://raw.githubusercontent.com/uedakoki/qulomb/main/docs/site/figures/cuda-hydrogen-relative.svg) |
| :---: | :---: |

[Measurement conditions](https://uedakoki.github.io/qulomb/en/benchmarks.html#benchmark-method)

## Development

- [Examples](https://github.com/uedakoki/qulomb/tree/main/examples/)
- [Documentation map](https://github.com/uedakoki/qulomb/blob/main/docs/README.md)
- [Formal specifications and verification](https://github.com/uedakoki/qulomb/blob/main/verification/README.md)

Use `just` after the [source setup](https://github.com/uedakoki/qulomb/blob/main/CONTRIBUTING.md#setup-and-build) for repository commands. Common commands are:

```bash
just test       # CPU-safe tests
just check      # normal quality gates
just test-metal # Metal build, diagnostics, and tests when available
```

See [CONTRIBUTING.md](https://github.com/uedakoki/qulomb/blob/main/CONTRIBUTING.md) for contributor and verification rules.

## License

Copyright 2026 UEDA, Koki

Qulomb's original code and documentation are licensed under [Apache-2.0](https://github.com/uedakoki/qulomb/blob/main/LICENSE).
Third-party components retain their own licenses; see [NOTICE](https://github.com/uedakoki/qulomb/blob/main/NOTICE) and
[third-party notices](https://github.com/uedakoki/qulomb/blob/main/THIRD_PARTY_NOTICES.txt).
