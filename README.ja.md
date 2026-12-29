# Qulomb

[English](README.md) | 日本語

ドキュメント · <https://uedakoki.github.io/qulomb/ja/>

Qulomb は [QURI Parts](https://github.com/QunaSys/quri-parts) のバックエンドとして使える、プレアルファ版の量子回路シミュレーターです。
`qulomb_quri` のサンプラーや推定器に QURI Parts の回路や状態を渡すと、
[CubeCL](https://github.com/tracel-ai/cubecl) を使って CPU、Apple Silicon の GPU（Metal）、Linux の GPU（CUDA・Vulkan）で計算できます。

## インストール

[Qulomb](https://pypi.org/project/qulomb/) は CPython 3.12 / 3.13 に対応します。
Apple Silicon（macOS 27.0 以上）の wheel は CPU と Metal、Linux x86_64（glibc 2.28 以上）の wheel は CPU に対応します。
Linux の [CUDA・Vulkan](https://uedakoki.github.io/qulomb/ja/gpu.html#linux-gpu) は 0.1.0a4 以降の wheel または対応機能を有効にしたソースビルドで利用できます。
CPU、CUDA、Vulkan は `f32` と `f64`、Metal は `f32` に対応します。

```sh
uv venv --python 3.13
. .venv/bin/activate
uv pip install 'qulomb[quri]' 'numpy<2.6'
```

NumPy 2.6 では、uv が Python 3.12 と 3.13 に未対応の古い Numba を選ぶことがあります。
pip を使う場合は `python -m pip install 'qulomb[quri]' 'numpy<2.6'` を実行します。

QURI Parts を使わずに Qulomb 単体で利用する場合は `uv pip install qulomb` でインストールできます。

## QURI Parts の回路を実行する

以下の例は CPU で動きます。[GPU で実行する](https://uedakoki.github.io/qulomb/ja/gpu.html)には `device` を変更します。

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

ベル状態を 1,000 回サンプリングし、`00`（キー 0）が 514 回、`11`（キー 3）が 486 回出た例です。シードが同じでも、デバイスによって回数は変わります。
手元の QURI Parts 回路を使う場合も、測定ゲートを含まない確定済みの回路を `sampler` に渡します。

[ユーザーガイド](https://uedakoki.github.io/qulomb/ja/quri.html)では、期待値の計算、測定を含む回路の実行、ノイズモデルの使い方を紹介します。

- [デバイスと QURI Parts の対応表](https://uedakoki.github.io/qulomb/ja/compatibility.html)
- [quri-parts-qulacs からの移行例](https://uedakoki.github.io/qulomb/ja/quri.html#migrate-from-qulacs)
- [Python API リファレンス](https://uedakoki.github.io/qulomb/ja/api/index.html)
- [QURI Parts ゲート一覧](https://uedakoki.github.io/qulomb/ja/compatibility.html#quri-conversion)
- [再現可能な Apple Silicon の VQE・ノイズワークフロー](https://uedakoki.github.io/qulomb/ja/workflows.html)

## ベンチマーク

### MacBook Air M4

| ![MacBook Air M4 · 水素鎖のエネルギー計算時間（秒）](docs/site/figures/hydrogen.svg) | ![Metal f32 を基準にした水素鎖の実行時間比](docs/site/figures/hydrogen-relative.svg) |
| :---: | :---: |

### GeForce RTX 4070 SUPER / Ryzen 9 7900X3D

| ![Linux f64 · 水素鎖のエネルギー計算時間（秒）](docs/site/figures/cuda-hydrogen.svg) | ![CUDA f64 を基準にした水素鎖の実行時間比](docs/site/figures/cuda-hydrogen-relative.svg) |
| :---: | :---: |

[測定条件](https://uedakoki.github.io/qulomb/ja/benchmarks.html#benchmark-method)

## 開発

- [サンプル](examples/)
- [ドキュメント案内](docs/README.md)
- [形式仕様と検証](verification/README.md)

[ソースのセットアップ](CONTRIBUTING.ja.md#セットアップとビルド)後、リポジトリのコマンドは
`just` を使って実行します。主なコマンドは次のとおりです。

```bash
just test       # CPU-safe tests
just check      # normal quality gates
just test-metal # Metal build, diagnostics, and tests when available
```

開発への参加と検証の規則は[開発への参加](CONTRIBUTING.ja.md)を参照してください。

## ライセンス

Copyright 2026 UEDA, Koki

Qulomb 独自のコードと文書は [Apache-2.0](LICENSE) でライセンスされています。
第三者のコンポーネントには各自のライセンスが適用されます。
[NOTICE](NOTICE) と[第三者に関する通知](THIRD_PARTY_NOTICES.txt)を参照してください。
