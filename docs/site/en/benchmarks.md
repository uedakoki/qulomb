(chemistry-benchmarks)=
# Molecular energy benchmarks

We compared Qulomb and Qulacs on molecular energy calculations for hydrogen chains and water.

(apple-m4)=
## MacBook Air M4

(hydrogen-timings)=
### Hydrogen chains

```{container} timing-plots
![Steady-state evaluation time for hydrogen chains in seconds](../figures/hydrogen.svg)

![Steady-state evaluation time for hydrogen chains relative to Metal f32](../figures/hydrogen-relative.svg)
```

(water-check)=
### Water (20 qubits)

![Steady-state evaluation time for water in seconds and relative to Metal f32](../figures/water.svg)

(cuda-benchmarks)=
## GeForce RTX 4070 SUPER / Ryzen 9 7900X3D

(cuda-hydrogen)=
### Hydrogen chains

```{container} timing-plots
![Steady-state evaluation time for hydrogen chains in seconds](../figures/cuda-hydrogen.svg)

![Steady-state evaluation time for hydrogen chains relative to CUDA f64](../figures/cuda-hydrogen-relative.svg)
```

(cuda-water)=
### Water (20 qubits)

![Steady-state evaluation time for water in seconds and relative to CUDA f64](../figures/cuda-water.svg)

(benchmark-method)=
## Measurement conditions

We used QURI Parts 0.30.0 on both machines. We timed parameter binding through readback of the Hamiltonian and identity expectations.
We excluded molecular integrals and circuit construction. Qulacs 0.6.14 shared one state between the two operators and used one thread on the CPU.

In each process, we excluded all warmup calls, then took the median of the steady-state times.
We then took the median across processes. Ratios use the time for the same molecule on Metal f32 (Mac) or CUDA f64 (Linux) as the denominator.
The Mac charts include results at different precisions.

On both machines, hydrogen chains covered 4–28 qubits on GPUs and 4–24 qubits on CPUs.
Qulomb CPU had no core limit on the Mac and had access to two cores on Linux. We measured Qulacs GPU only on Linux.

(mac-measurements)=
(linux-measurements)=
### Measurement counts on Mac and Linux

For small circuits, execution times continued to change after the first call, so we used more warmup calls for up to 20 qubits.
For each qubit count, we used the same number of calls for every route on both machines.
The last two columns show calls per process. Warmup includes the first call.

| Workload | Processes | Warmup calls | Steady-state calls |
| --- | ---: | ---: | ---: |
| 4–10 qubits | 5 | 61 | 60 |
| 12 and 14 qubits | 3 | 46 | 6 |
| 16–20 qubits, including water | 3 | 4 | 6 |
| 22–28 qubits | 1 | 1 | 1 |

For small circuits, times varied across processes even after warmup.
On the Mac, Qulomb CPU f32 timings for the 12-qubit hydrogen chain ranged from 6.23 to 12.03 ms across three processes.
The chart shows the median of 7.40 ms.
