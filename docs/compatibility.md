# 互換性マトリクス / Compatibility matrix

[日本語](#デバイスと精度) · [English](#devices-and-precision)

## デバイスと精度

Qulomb 0.1.0a4 はプレアルファ版です。`device` を明示し、必要に応じて `precision` を指定します。
既定の精度は `f32` です。

| デバイス | 精度 | 実行条件 |
| --- | --- | --- |
| CPU | `f32`、`f64` | `f64` は実験的な機能 |
| Metal | `f32` | Apple Silicon と対応ランタイム |
| CUDA | `f32`、`f64` | Linux、対応する NVIDIA GPU・ドライバー・実行時ライブラリ。実験的な機能 |
| Vulkan | `f32`、`f64` | Linux、Vulkan ローダーと GPU の ICD、SPIR-V、64 ビット整数演算。`f64` には `shaderFloat64` も必要。実験的な機能 |

0.1.0a4 の Linux x86_64 wheel は CPU・CUDA・Vulkan を同梱します。0.1.0a3 までは CPU 専用です。
ソースからビルドする場合は `cuda`、`vulkan`、`metal` のうち必要な機能を有効にします。
[配布対象](distribution.md)と[実行条件・デバイスの指定方法](user_guide.ja.md#バックエンドを選ぶ)を確認してください。

CUDA の `f64` と Vulkan の両精度では、状態ベクトルは最大 30 量子ビットです。
CUDA・Vulkan の密度行列は最大 15 量子ビットです。実際の上限は GPU のメモリ、バッファーの制限、
作業領域にも依存します。要求を満たせない場合はエラーになり、CPU への切り替えや精度の引き下げは行いません。

[QURI ゲート対応表](quri_gate_compatibility.md)と[測定を含む回路の実行方法](user_guide.ja.md#ネイティブ-quri-ショットランナー)を参照してください。
[デバイスと精度の形式定義](../verification/device-admission/Admission.lean)に選択条件を示します。
[形式仕様の索引](../verification/README.md)から関連する定理を確認できます。

## Devices and precision

Qulomb 0.1.0a4 is a pre-alpha release. Select a `device` explicitly and set
`precision` when needed. The default precision is `f32`.

| Device | Precision | Runtime requirements |
| --- | --- | --- |
| CPU | `f32`, `f64` | `f64` is experimental |
| Metal | `f32` | Apple Silicon and a compatible runtime |
| CUDA | `f32`, `f64` | Linux, a compatible NVIDIA GPU, driver and runtime libraries. Experimental |
| Vulkan | `f32`, `f64` | Linux, Vulkan loader and GPU ICD, SPIR-V and 64-bit integer operations. `f64` also requires `shaderFloat64`. Experimental |

The Linux x86_64 wheel for 0.1.0a4 includes CPU, CUDA and Vulkan. Linux wheels
through 0.1.0a3 support CPU only. For a source build, enable the `cuda`, `vulkan`
or `metal` features you need. See the [distribution guide](distribution.md) and
[device selection and runtime requirements](user_guide.md#selecting-a-backend).

CUDA `f64` and both Vulkan precisions support state vectors of up to 30 qubits.
CUDA and Vulkan density matrices support up to 15 qubits. GPU memory, buffer
limits and workspace requirements can lower these limits. Qulomb raises an error
if the request cannot run. It never switches to CPU or reduces precision.

See the [formal device and precision rules](../verification/device-admission/Admission.lean)
and the [index of formal definitions and theorems](../verification/README.md).

## GateKind coverage

The [Python API reference](https://uedakoki.github.io/qulomb/en/api/index.html) describes
circuit construction and validation. The [QURI gate catalog](quri_gate_compatibility.md)
lists conversion routes. Use the [dedicated shot runner](user_guide.md#native-quri-shot-runner)
for circuits with measurements.

## QURI Parts

The optional adapter provides samplers, estimators, state evaluation, overlap,
and selected noise models. The [QURI guide](user_guide.md#quri-parts) describes the
supported inputs and outputs. See the [known limitations](user_guide.md#known-limitations)
for the behavior of the locked QURI Parts version.

See the [backend guide](user_guide.md#selecting-a-backend) for public error types and fallback rules.
