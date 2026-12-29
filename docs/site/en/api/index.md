(python-api-reference)=
# Python API

(adapter-api)=
## QURI Parts backend

[Samplers and estimators](../quri.md) · [GPU selection](../gpu.md)

- Sample final states · {py:func}`~qulomb_quri.create_vector_sampler`
- Pauli expectations · {py:func}`~qulomb_quri.create_vector_estimator`
- Expected counts · {py:func}`~qulomb_quri.create_vector_ideal_sampler`
- Read classical bits · {py:func}`~qulomb_quri.create_shot_runner`
- Sample with a density matrix · {py:func}`~qulomb_quri.create_density_matrix_sampler`
- Sample noisy trajectories · {py:func}`~qulomb_quri.create_stochastic_vector_sampler`
- Convert a circuit · {py:func}`~qulomb_quri.convert_circuit`
- Circuit reuse · {py:func}`~qulomb_quri.compile_circuit`
- Synchronous jobs · {py:class}`~qulomb_quri.QulombSamplingBackend`
- Marginal probabilities · {py:func}`~qulomb_quri.get_marginal_probability`

(core-api)=
## Use Qulomb directly

| Task | API | Result |
| --- | --- | --- |
| Finish building a circuit | {py:meth}`qulomb.CircuitBuilder.build` | {py:class}`qulomb.Circuit` |
| Run a circuit | {py:meth}`qulomb.Simulator.run` | {py:class}`qulomb.StateVector` |
| Inspect basis probabilities | {py:meth}`qulomb.StateVector.probabilities` | Array of probabilities |
| Count measurements | {py:meth}`qulomb.Simulator.run_shots` | Counts by classical register value |

[Examples](../guide.md)

(modules)=
## Module reference

```{toctree}
:maxdepth: 1

qulomb_quri
qulomb
```
