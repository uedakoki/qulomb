# Qulomb user guide

English | [日本語](user_guide.ja.md)

This guide shows how to use the public Python and QURI Parts APIs. See the
[compatibility matrix](compatibility.md) for supported backends and gates.

For an already-built CPU + Metal wheel, follow the
[wheel installation and support policy](distribution.md). PyPI publication is
pending; checkout development still uses Python 3.13.

## Install a checkout

Qulomb is pre-alpha and does not publish a wheel yet. Use a repository checkout:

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
`quri-parts-rust` at `>=0.27.0`; the current `uv.lock` resolves all three to
`0.27.0`. Use `--locked` to reproduce that resolution. Test and CI results
identify the versions and backends actually checked; the dependency range is
not a guarantee for every later version. The generated gate catalog retains
its frozen 0.25.1 provenance independently of these dependencies.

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
little-endian indexing: qubit `0` is the least-significant bit. The builder
supports the current 21-gate vocabulary listed in the
[Python API reference](api_reference.md) and the gate rows of the
[compatibility matrix](compatibility.md).

Run the checked-in scripts from the repository root when you want a longer
example:

```bash
uv run python examples/bell_state.py
uv run python examples/ghz_state.py
```

## Precision and initial state

`f32` is the default precision. CPU `f64` is an experimental CPU-only path:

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

CPU accepts `complex64` for `f32` and `complex128` for `f64`. Metal accepts the
`f32`/`complex64` form when its runtime is available. Invalid shape, dtype,
normalization, finiteness, or basis range is rejected at the public boundary.
See [Python API](user_guide.md#precision-and-initial-state) and
[error model](user_guide.md#selecting-a-backend) for the complete boundary.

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
work on CPU `f32`/`f64`, Metal `f32`, and experimental CUDA `f32`:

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
shot runner is the documented route for measured QURI circuits. See the
[QURI adapter specification](user_guide.md#native-quri-shot-runner)
for result, ordering, validation, and backend boundaries.

The estimator owns a selected-precision copy of QSV amplitudes and applies its
attached concrete circuit once. It reuses prepared state only for the same
state object; pass a new object after changing a vector in place. The adapter
also provides `convert_circuit`, `convert_operator`, and the explicit
`convert_parametric_circuit` binding helper. Direct parametric execution,
non-Pauli observables, and arbitrary initial-state input beyond QSV remain
outside the current public adapter surface. CUDA `f32` estimator requests are
supported experimentally for CQS and QSV with
`PauliLabel`/`Operator` `X`/`Y`/`Z` terms through native general-Pauli
reduction. CUDA `f32` sampler and ideal-sampler requests use the native
execution path and materialize only a private probability vector for host-side
sampling or weighting. CUDA `f64`, state types beyond CQS/QSV, and
unsupported/new gate payloads remain unsupported.
Unsupported requests fail explicitly; they do not fall back to CPU, Metal, or a
reference simulator.

QURI Parts standard estimator helpers can wrap the base estimator for
`CircuitQuantumState` and `ParametricCircuitQuantumState` on CPU `f32`/`f64`,
Metal `f32`, and experimental CUDA `f32`. `create_general_estimator_from_estimator`
provides normal, parametric, concurrent, and concurrent-parametric forms with
QURI broadcast semantics and input order; concurrent calls are evaluated
sequentially. The standard parameter-shift gradient, numerical gradient, and
parameter-shift Hessian helpers are supported through that wrapper. On CUDA,
select the CUDA base estimator explicitly; QURI performs parameter binding and
derivative arithmetic on the host while circuit simulation stays on CUDA.
CUDA unavailable, unsupported gate/input, and execution errors propagate through
the wrapper without CPU, Metal, or reference fallback. CUDA helper composition
through the general and derivative helpers is limited to CQS and parametric
CQS. Separately, QURI's `create_parametric_estimator(base_estimator)` accepts
`ParametricQuantumStateVector`: binding produces a QSV evaluated by the same
base estimator, including experimental CUDA `f32`. QSV composition through
the general and derivative helpers and CUDA `f64` remain outside this
integration. The base estimator owns `close()` and its context manager;
the QURI wrapper has no `close()` and shared instance thread-safety is not
guaranteed. Custom binding or differentiation engines and native parallel
execution remain outside this integration. See the [helper example](../examples/quri_estimator_helpers.py)
and the [estimator helper contract](user_guide.md#quri-parts).

### Parametric and sampling helpers

QURI Parts 0.27.0 standard helpers can derive parametric samplers from the
regular or concurrent sampler, and can build sampling estimators from the
concurrent sampler. Sampling estimators return an `Estimate` whose `.value` is
the expectation estimated from counts and whose `.error` is the statistical
standard error. The standard helper composition covers
`CircuitQuantumState` and `ParametricCircuitQuantumState` on CPU `f32`/`f64`,
Metal `f32`, and CUDA `f32` through the standard QURI Parts 0.27.0 parameter,
concurrent, and sampling-estimator helpers. The existing `QuantumStateVector` estimator path remains
available as shown in the estimator example above. CUDA standard/ideal sampler
execution and helper composition use the explicit f32 probability bridge, with
sampling and estimator counts processed on the host.

The adapter also provides `create_vector_state_sampler`,
`create_concurrent_vector_state_sampler`, and `create_vector_ideal_state_sampler`
for CQS/QSV on CPU `f32`/`f64`, Metal `f32`, and CUDA `f32`. A QSV's amplitudes
are copied at the selected precision and its attached circuit is applied once;
the caller's input is unchanged. QURI's
`create_parametric_state_sampler_from_state_sampler` and `GeneralSampler`
compose these factories, including parametric QSV. This is a separate
[StateSampler contract](user_guide.md#quri-parts), with no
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
to the host, and calculate magnitude-squared overlap with NumPy. CPU
`f32`/`f64`, Metal `f32`, and experimental CUDA `f32` are accepted; see the
[overlap example](../examples/quri_overlap.py).

For a QURI `NoiseModel`, density-matrix factories evaluate the mean channel
action exactly; stochastic-vector samplers draw an independent noise trajectory
for each shot. Both cover the 13 channels and three standard placements listed
in the [noise contracts](user_guide.md#state-evaluation-overlap-and-noise).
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
error, and state-size estimates from a small reproducible run. Qulomb is not yet available on PyPI.

### Known limitations

- Published QURI Parts 0.27.0 loses non-empty `MeasurementNoise.qubit_indices`
  in its resolver, so that selector can affect all qubits in the terminal flush.
  Neither noise route guarantees non-empty selector parity. Empty/all-qubit
  selectors and the other placements remain covered. The examples above use
  `BitFlipNoise` and avoid this limitation; check the upstream resolver behavior before depending on a non-empty selector. Qulomb does not repair the selector or substitute an
  unreleased dependency.
- Metal/CUDA `f64`, direct unbound parametric execution through public adapter
  factories, and general/derivative estimator helpers on QSV remain unsupported.
- Backend availability depends on the build and host. The
  [compatibility matrix](compatibility.md) records maturity
  separately from runtime evidence; these examples make no GPU availability claim.

## Selecting a backend

Backend selection is explicit:

```python
from qulomb import Simulator

cpu = Simulator(device="cpu")
metal = Simulator(device="metal")
cuda = Simulator(device="cuda", precision="f32")
```

For an explicit Metal source build and runtime check, follow
[the optional Metal setup](../CONTRIBUTING.md#optional-metal-checks).

CPU is the portable development path. Metal is a formal Apple Silicon backend,
but can be unavailable on a particular build or host. CUDA `f32` statevector
execution is experimental and is accepted only by a native extension built with
the CUDA feature. A known-but-unavailable backend raises
`DeviceUnavailableError`; an unsupported device or capability raises the
corresponding structured error. No explicit backend request is silently changed
to another device.

Use the [compatibility matrix](compatibility.md) for the current
maturity and environment status, and the [error model](user_guide.md#selecting-a-backend)
for error precedence and mappings.

## Where to look next

- [Python API reference](api_reference.md)
- [Documentation map](README.md)
