(start-here)=
# Qulomb

Qulomb は [QURI Parts](https://quri-sdk.qunasys.com/docs/tutorials/quri-parts/) のバックエンドとして使える量子回路シミュレーターです。
[CubeCL](https://burn.dev/books/cubecl/) で実装した計算カーネルにより、CPU、Apple Silicon（Metal）、Linux GPU（CUDA・Vulkan）に対応します。

```{container} start-links
[クイックスタート](quickstart.md) [インストール](install.md) [Python API](api/index.md) [対応表](compatibility.md) [目的から探す](#choose-api)
```

(install-command)=
[仮想環境](install.md)で QURI Parts と一緒にインストールします。

```sh
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6'
```

{download}`marimo ノートブックをダウンロード <qulomb_example_index.py>` · {ref}`実行方法 <marimo>`

この例は CPU で動きます。[GPU で実行する](gpu.md)には、使うデバイスを明示します。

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

ベル状態では `00`（キー 0）と `11`（キー 3）がそれぞれ確率 1/2 で現れます。

(choose-api)=
## 目的から探す

- {ref}`quri-parts-qulacs から移行する <migrate-from-qulacs>`
- {ref}`GPU を設定する（Metal・CUDA・Vulkan） <gpu-execution>`
- {ref}`デバイスごとの対応精度を調べる <device-support>`
- {ref}`QURI Parts の対応ゲートを調べる <quri-conversion>`
- {ref}`出現回数と期待回数を比べる <standard-and-ideal>`
- {ref}`パウリ演算子の期待値を求める <parametric-and-sampling-helpers>`
- {ref}`回路の途中で測定する <native-quri-shot-runner>`
- {ref}`状態ベクトルや重なりを求める <state-evaluation-overlap-and-noise>`
- [最適化やノイズを試す](workflows.md)
- [QURI Parts を使わずに回路を組む](guide.md)
- [分子計算の実行時間を比べる](benchmarks.md)

[GitHub](https://github.com/uedakoki/qulomb) · [問題を報告](https://github.com/uedakoki/qulomb/issues)

```{toctree}
:hidden:
:caption: はじめに

クイックスタート <quickstart>
インストール <install>
```

```{toctree}
:hidden:
:caption: ガイド

QURI Parts <quri>
GPU で実行 <gpu>
VQE とノイズ <workflows>
Qulomb の直接利用 <guide>
```

```{toctree}
:hidden:
:caption: リファレンス

Python API <api/index>
対応表（デバイス・ゲート） <compatibility>
ベンチマーク <benchmarks>
```
