# Qulomb user guide

English | [日本語](user_guide.ja.md)

This guide covers the Python API and QURI Parts integration in Qulomb 0.1.0a4.
The [English site](https://uedakoki.github.io/qulomb/en/) includes examples and API documentation.
See the [compatibility matrix](compatibility.md) for supported backends and gates.

For installation from PyPI and supported targets, see the
[distribution guide](distribution.md#install-from-pypi).

## Install a checkout

Use a repository checkout for development with Python 3.13:

```bash
git clone https://github.com/uedakoki/qulomb.git
cd qulomb
uv python install 3.13
uv sync --locked --extra quri
```

Install the native compiler/linker, Rust/rustup, and uv following the
[prerequisites and source setup](../CONTRIBUTING.md#prerequisites). The checkout
selects Python 3.13 and Rust 1.99.1; Nix remains an optional setup path. After
editing native Rust sources, run `just rebuild` before testing Python usage.
The package's base dependency is NumPy. QURI examples additionally need the
optional `quri` extra.

The extra requires `quri-parts-core`, `quri-parts-circuit`, and
`quri-parts-rust` at `>=0.28.0`; the current `uv.lock` resolves all three to
`0.28.0`. Use `--locked` to reproduce that resolution. Gate availability depends on the SDK version.
See the [QURI gate catalog](quri_gate_compatibility.md) for requirements such as those for `Permutation`.

```bash
uv run --locked --extra quri python examples/quri_sampler.py
uv run --locked --extra quri python examples/quri_estimator.py
```

## Build a CPU circuit

`CircuitBuilder` is a mutable fluent builder. `build()` returns an immutable
`Circuit` snapshot, which is then passed to an explicit `Simulator`:

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
state = Simulator(device="cpu").run(circuit)

print(state.to_numpy())  # independent, writeable NumPy copy
print(state.to_numpy_view())  # read-only NumPy view
print(state.probabilities())  # computational-basis probabilities
print(state.norm())
```

The Bell-state circuit has support at basis indices `0` and `3`. Qulomb uses
little-endian indexing. Qubit `0` is the least-significant bit. See the
[Python API reference](https://uedakoki.github.io/qulomb/en/api/index.html) for the builder's gate methods.

Run the checked-in scripts from the repository root when you want a longer
example:

```bash
uv run python examples/bell_state.py
uv run python examples/ghz_state.py
```

## Precision and initial state

`f32` is the default precision. CPU, CUDA and Vulkan also support `f64`. Metal supports `f32` only.

```python
from qulomb import Simulator

f32_state = Simulator(device="cpu", precision="f32").run(circuit)
f64_state = Simulator(device="cpu", precision="f64").run(circuit)
```

Initial state is scoped to one `run()` call. Use a little-endian basis index or
a normalized NumPy statevector whose dtype matches the selected precision:

```python
import numpy as np

basis_state = Simulator(device="cpu").run(circuit, initial_state=3)
vector = np.array([1, 0, 0, 0], dtype=np.complex64)
zero_state = Simulator(device="cpu").run(circuit, initial_state=vector)
```

Use `complex64` arrays for `f32` and `complex128` arrays for `f64`. Invalid shape, dtype,
normalization, finiteness, or basis range is rejected at the public boundary.
See the [Python API](https://uedakoki.github.io/qulomb/en/api/index.html) and
[device errors](#selecting-a-backend) for details.

## Sampling and measurements

The native Python API exposes sparse counts for shot execution. Mid-circuit
measurement is part of this native circuit surface:

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(1, n_clbits=1).h(0).measure(0, 0).build()
counts = Simulator(device="cpu").run_shots(circuit, 100, seed=7)
print(counts)
```

`run_shots()` returns a `dict[int, int]` of non-zero classical results. Generic
QURI `convert_circuit()` keeps `Measurement` unsupported, while the adapter's
dedicated shot runner can send measured QURI circuits to this native route; see
the [QURI adapter specification](user_guide.md#quri-parts).

## QURI Parts

Install the optional group and use the adapter factories with a concrete QURI
circuit:

```python
from qulomb_quri import (
    create_concurrent_vector_sampler,
    create_vector_ideal_sampler,
    create_vector_sampler,
)
from quri_parts.circuit import QuantumCircuit

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)

sample = create_vector_sampler(device="cpu", seed=7)(circuit, 1000)
ideal = create_vector_ideal_sampler(device="cpu")(circuit, 1000)
batch = create_concurrent_vector_sampler(device="cpu", seed=7)([(circuit, 1000), (circuit, 1000)])
print(sample)
print(ideal)
print(batch)
```

`create_concurrent_vector_sampler()` returns QURI Parts' `ConcurrentSampler`.
It consumes an iterable of `(circuit, shots)` pairs eagerly, samples each pair
sequentially through one base sampler, and returns count mappings in input order.
An empty iterable returns `[]`. The per-pair validation, `shots=0` behavior,
precision support, errors, and native fallback rules are the same as for
`create_vector_sampler()`. A seeded factory is reproducible for the same
sequential call sequence; thread sharing is not guaranteed. The factory does
not retain native execution resources or expose `close()`.

The estimator accepts Pauli operators and a
`CircuitQuantumState`/`GeneralCircuitQuantumState` (CQS) or `QuantumStateVector`
(QSV) carrying initial amplitudes and an attached concrete circuit. These inputs
work with `f32` and `f64` on CPU, CUDA and Vulkan, and with `f32` on Metal.

```python
import numpy as np

from qulomb_quri import create_vector_estimator
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

quri_state = GeneralCircuitQuantumState(2, circuit)
estimate = create_vector_estimator(device="cpu")(pauli_label("Z0 Z1"), quri_state)
print(estimate.value)

qsv_state = QuantumStateVector(
    2,
    vector=np.array([1, 0, 0, 0], dtype=np.complex128),
    circuit=circuit,
)
qsv_estimate = create_vector_estimator(device="cpu", precision="f64")(
    pauli_label("Z0 Z1"), qsv_state
)
assert np.allclose(qsv_estimate.value, 1.0)
```

### Native QURI shot runner

The [native QURI shot runner example](../examples/quri_shot_runner.py) builds a
deterministic `X(0)` circuit, measures `q0` into `c0`, and prints
`classical_counts` with its total. Run it from the repository root:

```bash
uv run --extra quri python examples/quri_shot_runner.py
```

The generic `convert_circuit()` route still rejects `Measurement`; the public
shot runner handles measured QURI circuits. See the [formal measurement rules](../verification/pair-index/Measurement.lean)
for classical bit writes and result ordering.

### Estimators and derivative helpers

The estimator owns a selected-precision copy of QSV amplitudes and applies its
attached concrete circuit once. It reuses prepared state only for the same
state object; pass a new object after changing a vector in place. The adapter
also provides `convert_circuit`, `convert_operator`, and the explicit
`convert_parametric_circuit` binding helper. Direct parametric execution,
non-Pauli observables, and arbitrary initial-state input beyond QSV remain
outside the public adapter API. CUDA and Vulkan estimators evaluate Pauli terms
in `PauliLabel` or `Operator` on the GPU. On those backends, standard and ideal
samplers compute probabilities at the selected precision and transfer the
probability vector to the host for draws or weighting.

QURI Parts standard estimator helpers can wrap the base estimator for
`CircuitQuantumState` and `ParametricCircuitQuantumState` with `f32` and `f64`
on CPU, CUDA and Vulkan, and with `f32` on Metal. `create_general_estimator_from_estimator`
provides normal, parametric, concurrent, and concurrent-parametric forms with
QURI broadcast semantics and input order; concurrent calls are evaluated
sequentially. The standard parameter-shift gradient, numerical gradient, and
parameter-shift Hessian helpers are supported through that wrapper. For GPU execution,
select the device on the base estimator. QURI binds parameters and computes
derivatives on the host while the selected device runs the circuit.
Unavailable devices and unsupported inputs raise errors. Use CQS or parametric
CQS with the general and derivative helpers.
QURI's `create_parametric_estimator(base_estimator)` also accepts
`ParametricQuantumStateVector`. Binding produces a QSV for the same base estimator.
The base estimator owns `close()` and its context manager;
the QURI wrapper has no `close()` and shared instance thread-safety is not
guaranteed. Custom binding or differentiation engines and native parallel
execution remain outside this integration. See the [helper example](../examples/quri_estimator_helpers.py)
and the [formal estimator helper rules](../verification/pair-index/EstimatorHelpers.lean).

### Parametric and sampling helpers

QURI Parts 0.28.0 standard helpers can derive parametric samplers from the
regular or concurrent sampler, and can build sampling estimators from the
concurrent sampler. Sampling estimators return an `Estimate` whose `.value` is
the expectation estimated from counts and whose `.error` is the statistical
standard error. The standard helper composition covers
`CircuitQuantumState` and `ParametricCircuitQuantumState` with `f32` and `f64`
on CPU, CUDA and Vulkan, and `f32` on Metal through the standard QURI Parts 0.28.0 parameter,
concurrent, and sampling-estimator helpers. The existing `QuantumStateVector` estimator path remains
available as shown in the estimator example above. On CUDA and Vulkan, sampling and estimator counts
are processed on the host.

The adapter also provides `create_vector_state_sampler`,
`create_concurrent_vector_state_sampler`, and `create_vector_ideal_state_sampler`
for CQS/QSV with `f32` and `f64` on CPU, CUDA and Vulkan, and `f32` on Metal.
The adapter copies a QSV's amplitudes at the selected precision and applies its circuit once.
The caller's input is unchanged. QURI's
`create_parametric_state_sampler_from_state_sampler` and `GeneralSampler`
compose these factories, including parametric QSV. This is a separate
[sampler example](https://uedakoki.github.io/qulomb/en/quri.html#general-samplers), with no
independent native parallel execution or implicit backend fallback.

See the [sampler helper example](../examples/quri_sampler_helpers.py) for the
complete composition with parametric circuits and sampling estimators.
Run the complete QURI examples with:

```bash
uv run --extra quri python examples/quri_sampler.py
uv run --extra quri python examples/quri_sampler_helpers.py
uv run --extra quri python examples/quri_estimator.py
uv run --extra quri python examples/quri_estimator_helpers.py
uv run --extra quri python examples/quri_shot_runner.py
```

### State evaluation, overlap, and noise

`evaluate_state_to_vector(state, device=..., precision=...)` evaluates CQS/QSV
once and returns a QURI QSV with an empty circuit. The exact overlap and
weighted-sum overlap factories use this route, read both full amplitude vectors
to the host, and calculate magnitude-squared overlap with NumPy. They accept
`f32` and `f64` on CPU, CUDA and Vulkan, and `f32` on Metal. See the
[overlap example](../examples/quri_overlap.py).

For a QURI `NoiseModel`, density-matrix factories evaluate the mean channel
action exactly; stochastic-vector samplers draw an independent noise trajectory
for each shot. Both support 13 channels and reject circuits with mid-circuit
measurements or `Permutation`. See the [formal noise model](../verification/noise-source/Kraus.lean)
and the [readout noise example](https://uedakoki.github.io/qulomb/en/quri.html#measurement-noise).
The [density-matrix example](../examples/quri_density_matrix.py) demonstrates
expectations, counts, and ideal weights. The
[stochastic example](../examples/quri_stochastic_sampler.py) composes a noisy
sampler with QURI's sampling estimator:

```bash
uv run --locked --extra quri python examples/quri_overlap.py
uv run --locked --extra quri python examples/quri_density_matrix.py
uv run --locked --extra quri python examples/quri_stochastic_sampler.py
```

### Small research workflows

For repeated parameter updates and a same-condition sampling/density comparison,
follow the [Apple Silicon workflows](apple_silicon_workflows.md). They include
CPU `f64` references, CPU/Metal `f32` results, wall-time boundaries, statistical
error, and state-size estimates from a small reproducible run.

### Known limitations

- Metal `f64`, direct execution of unbound parametric circuits through public
  adapter factories, and general or derivative estimator helpers on QSV are unsupported.
- `convert_circuit()` rejects mid-circuit measurements. Use `create_shot_runner()`
  for measured circuits.
- See the [compatibility matrix](compatibility.md) for precision and memory limits.

## Selecting a backend

Choose one backend with `device`. This example flips a qubit on the CPU and
shows that the probability of basis state 1 is 1.

```python
from qulomb import CircuitBuilder, Simulator

simulator = Simulator(device="cpu", precision="f32")
state = simulator.run(CircuitBuilder(1).x(0).build())
print(state.probabilities())  # [0. 1.]
```

To run on a GPU, replace `"cpu"` with `"metal"`, `"cuda"`, or `"vulkan"` as
appropriate for your system. CUDA and Vulkan also accept `precision="f64"`
on devices that support double precision.

Metal requires an Apple Silicon GPU and a compatible runtime. For a source build,
see [the optional Metal setup](../CONTRIBUTING.md#optional-metal-checks).

The Linux x86_64 wheel for 0.1.0a4 includes CPU, CUDA and Vulkan. Linux wheels
through 0.1.0a3 support CPU only. CPU execution needs no GPU driver. For a source
build, see [the Linux GPU instructions](../CONTRIBUTING.md#check-cuda-and-vulkan-on-linux).

- **CUDA** uses device 0 among the CUDA devices visible to the process. Use a
  compatible NVIDIA GPU and driver. The process must be able to load
  `libcuda.so.1`, `libnvidia-ptxjitcompiler.so.1` and compatible versions of
  NVRTC (`libnvrtc.so` and `libnvrtc-builtins.so`).
- **Vulkan** requires the Vulkan loader (`libvulkan.so.1`) and the GPU vendor's
  installable client driver (ICD). Set `QULOMB_VULKAN_ADAPTER` to the exact
  physical GPU `deviceName` from `vulkaninfo --summary`. Qulomb accepts discrete
  and integrated GPUs. It requires SPIR-V and 64-bit integer operations.
  Double precision also requires `shaderFloat64`.

```sh
vulkaninfo --summary
export QULOMB_VULKAN_ADAPTER='NVIDIA GeForce RTX 4070 SUPER'
```

Replace the example name with your GPU's name before starting Python.
A missing adapter or unavailable device raises `DeviceUnavailableError`.
Choosing CUDA or Vulkan in a build without that feature raises `UnsupportedDeviceError`.
Unsupported precision or capabilities raise `UnsupportedCapabilityError`.
Qulomb never switches to CPU or reduces the requested precision.

## Where to look next

- [Python API reference](https://uedakoki.github.io/qulomb/en/api/index.html)
- [Index of formal definitions and theorems](../verification/README.md)
- [Documentation map](README.md)
