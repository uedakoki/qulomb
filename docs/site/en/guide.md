(build-a-cpu-circuit)=
# Use Qulomb’s Python API directly

Use {ref}`Qulomb alone <install-standalone>` to prepare a Bell state and compute its basis probabilities.

{download}`Download the marimo notebook <qulomb_example_guide.py>` · {ref}`How to run it <marimo>`

This example runs on the CPU. See [GPU selection](gpu.md) for other devices.

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
state = Simulator(device="cpu").run(circuit)
print([round(float(p), 5) for p in state.probabilities()])
```

```text
[0.5, 0.0, 0.0, 0.5]
```

`probabilities()` returns probabilities in the order `00`, `01`, `10`, `11`.

Reuse the circuit returned by `build()`. For {py:obj}`StateVector <qulomb.StateVector>` amplitudes, use `to_numpy()` for a copy or `to_numpy_view()` for a read-only view.

(sampling-and-measurements)=
## Measure qubits and count shots

Use `run_shots()` for circuits with measurements. Each shot starts at zero. Gates after a measurement act on the collapsed state.

```python
from qulomb import CircuitBuilder, Simulator

builder = CircuitBuilder(2, n_clbits=2).h(0).cnot(0, 1)
circuit = builder.measure([0, 1], [0, 1]).build()
counts = Simulator(device="cpu").run_shots(circuit, shots=1000, seed=7)
print(counts.get(0, 0), counts.get(3, 0))
```

```text
491 509
```

Next, prepare `01` and swap the classical destinations.

```python
from qulomb import CircuitBuilder, Simulator

builder = CircuitBuilder(2, n_clbits=2)
circuit = builder.x(0).measure([0, 1], [1, 0]).build()
print(Simulator(device="cpu").run_shots(circuit, shots=8, seed=7))
```

```text
{2: 8}
```

Keys are final classical register values. Values are counts.

(bit-order)=
## Read bit order

Bit 0 is least significant. Here `q1 q0 = 01` maps to `c1 c0 = 10` (key 2). Unwritten bits stay zero. The last write wins.

Zero shots give `{}`. Positive shots without measurements give `{0: shots}`. To sample the final state, use a {ref}`QURI sampler <standard-and-ideal>`.

(precision-and-initial-state)=
## Choose precision and the initial state

`initial_state` defaults to all zeros. Pass a basis index in `[0, 2**n)` or a finite, normalized array of shape `(2**n,)`. Use `numpy.complex64` for `f32` and `numpy.complex128` for `f64`.

This array is equivalent to `initial_state=1` (`01`).

```python
import numpy as np
from qulomb import CircuitBuilder, Simulator

initial = np.array([0, 1, 0, 0], dtype=np.complex64)
circuit = CircuitBuilder(2).x(1).build()
sim = Simulator(device="cpu", precision="f32")
state = sim.run(circuit, initial_state=initial)
print(int(state.probabilities().argmax()))
```

```text
3
```

(selecting-a-backend)=
## Select a backend

Use `Simulator(device="cpu", precision="f64")` for double precision on the CPU. See {ref}`precision by device <device-support>`.

(where-to-look-next)=
## Where to go next

[QURI Parts](quri.md) · {ref}`Gate list <gatekind-coverage>` · {py:obj}`Simulator <qulomb.Simulator>`
