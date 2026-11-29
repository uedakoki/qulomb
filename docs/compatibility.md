# Compatibility matrix

Qulomb is pre-alpha. This page describes the current Python API and optional
QURI Parts adapter, not a stable version or performance guarantee.

| Backend | Precision | Current support |
| --- | --- | --- |
| CPU | `f32` (default) | Statevector execution, sampling and measurements |
| CPU | `f64` | Experimental; statevector input uses `numpy.complex128` |
| Metal | `f32` | Apple Silicon with available Metal runtime; no CPU fallback |
| CUDA | `f32` | Experimental, explicitly enabled source builds only; not in the initial wheels |
| Metal or CUDA | `f64` | Unsupported |

See the [user guide](user_guide.md#selecting-a-backend) for backend setup and
errors. The [distribution guide](distribution.md) describes wheel targets
separately from API availability.

## GateKind coverage

The [Python API reference](api_reference.md) describes
circuit construction and validation. The [generated QURI gate
catalog](quri_gate_compatibility.md) lists the QURI conversions, including gates
that are not supported. Generic QURI conversion does not accept measurement;
use the [dedicated shot runner](user_guide.md#native-quri-shot-runner).

## QURI Parts

The optional adapter provides samplers, estimators, state evaluation, overlap,
and selected noise models. The [QURI guide](user_guide.md#quri-parts) describes the
supported inputs and outputs. See the [known limitations](user_guide.md#known-limitations)
for the behavior of the locked QURI Parts version.

See the [backend guide](user_guide.md#selecting-a-backend) for public error types and fallback rules.
