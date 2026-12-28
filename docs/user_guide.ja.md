# Qulomb ユーザーガイド

[English](user_guide.md) | 日本語

このガイドでは Qulomb 0.1.0a4 の Python API と QURI Parts 連携を紹介します。
[日本語サイト](https://uedakoki.github.io/qulomb/ja/)で実行例と API を参照できます。
対応範囲は[互換性マトリクス](compatibility.md)にまとめています。

PyPI からのインストール方法と対応環境は[配布ガイド](distribution.md#install-from-pypi)を参照してください。

## リポジトリからインストールする

開発する場合はリポジトリを取得し、Python 3.13 を使います。

```bash
git clone https://github.com/uedakoki/qulomb.git
cd qulomb
uv python install 3.13
uv sync --locked --extra quri
```

[前提条件とソースのセットアップ](../CONTRIBUTING.ja.md#前提条件)に従って、
ネイティブコンパイラー・リンカー、Rust/rustup、uv をインストールしてください。
リポジトリは Python 3.13 と Rust 1.99.1 を選択し、Nix は任意のセットアップ経路です。
Rust ソースを編集したら、Python で試す前に `just rebuild` を実行してください。
基本の依存パッケージは NumPy です。QURI の例にはオプションの `quri` extra も必要です。

extra は `quri-parts-core`、`quri-parts-circuit`、`quri-parts-rust` の `>=0.28.0` を要求し、
現在の `uv.lock` は3つとも `0.28.0` に解決します。`--locked` を使うと同じ解決を再現できます。
利用できるゲートは SDK の版によって異なります。[QURI ゲート対応表](quri_gate_compatibility.md)で
`Permutation` などの条件を確認してください。

```bash
uv run --locked --extra quri python examples/quri_sampler.py
uv run --locked --extra quri python examples/quri_estimator.py
```

## CPU 用の回路を作る

`CircuitBuilder` は、メソッドを連結して操作できる可変のビルダーです。
`build()` は不変の `Circuit` スナップショットを返します。
これを、明示的に作成した `Simulator` に渡します。

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
state = Simulator(device="cpu").run(circuit)

print(state.to_numpy())  # independent, writeable NumPy copy
print(state.to_numpy_view())  # read-only NumPy view
print(state.probabilities())  # computational-basis probabilities
print(state.norm())
```

このベル状態の回路では、基底インデックス `0` と `3` の振幅が非ゼロになります。
Qulomb はリトルエンディアンのインデックスを使用し、量子ビット `0` が最下位ビットです。
ゲートの追加方法は [Python API リファレンス](https://uedakoki.github.io/qulomb/ja/api/index.html)を参照してください。

より長い例は、リポジトリに含まれるスクリプトをルートから実行して確認できます。

```bash
uv run python examples/bell_state.py
uv run python examples/ghz_state.py
```

## 精度と初期状態

既定の精度は `f32` です。CPU・CUDA・Vulkan は `f64` も使えます。Metal は `f32` のみです。

```python
from qulomb import Simulator

f32_state = Simulator(device="cpu", precision="f32").run(circuit)
f64_state = Simulator(device="cpu", precision="f64").run(circuit)
```

初期状態は `run()` の呼び出しごとに指定します。
リトルエンディアンの基底インデックス、または選択した精度に dtype が一致する
正規化済みの NumPy 状態ベクトルを使用してください。

```python
import numpy as np

basis_state = Simulator(device="cpu").run(circuit, initial_state=3)
vector = np.array([1, 0, 0, 0], dtype=np.complex64)
zero_state = Simulator(device="cpu").run(circuit, initial_state=vector)
```

`f32` には `complex64`、`f64` には `complex128` の配列を使います。
形状、dtype、正規化、有限性、基底インデックスの範囲に不正がある入力は、公開 API の境界で拒否します。
[Python API](https://uedakoki.github.io/qulomb/ja/api/index.html)と[デバイスのエラー](#バックエンドを選ぶ)を参照してください。

## サンプリングと測定

ネイティブ Python API は、ショット実行の結果を疎なカウントとして返します。
回路の途中の測定も、このネイティブ回路 API に含まれます。

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(1, n_clbits=1).h(0).measure(0, 0).build()
counts = Simulator(device="cpu").run_shots(circuit, 100, seed=7)
print(counts)
```

`run_shots()` は、カウントが非ゼロの古典的な測定結果を `dict[int, int]` として返します。
汎用の QURI `convert_circuit()` は `Measurement` をサポートしていませんが、
アダプターの専用ショットランナーを使うと、測定を含む QURI 回路をこのネイティブ実行経路に渡せます。
詳細は [QURI アダプター仕様](user_guide.ja.md#quri-parts)を参照してください。

## QURI Parts

オプションの依存グループをインストールし、パラメーターが確定した QURI 回路と
アダプターのファクトリーを使用します。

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

`create_concurrent_vector_sampler()` は QURI Parts の `ConcurrentSampler` を返します。
`(circuit, shots)` のペアを含む iterable を遅延せずに消費し、一つの基本サンプラーで
各ペアを順番にサンプリングして、入力順にカウントのマッピングを返します。
空の iterable に対しては `[]` を返します。ペアごとの検証、`shots=0` の動作、
対応精度、エラー、ネイティブ実行のフォールバック規則は `create_vector_sampler()` と同じです。
シードを指定したファクトリーは、同じ順序の逐次呼び出しに対して再現性を持ちます。
スレッド間での共有は保証しません。ファクトリーはネイティブ実行リソースを保持せず、
`close()` も公開しません。

推定器は Pauli 演算子と `CircuitQuantumState` / `GeneralCircuitQuantumState`（CQS）、
または初期振幅と確定済み回路を持つ `QuantumStateVector`（QSV）を受け付けます。
これらの入力は CPU・CUDA・Vulkan の `f32` と `f64`、Metal の `f32` で利用できます。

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

### ネイティブ QURI ショットランナー

[ネイティブ QURI ショットランナーの例](../examples/quri_shot_runner.py)は、
結果が確定的な `X(0)` 回路を作り、`q0` を `c0` に測定して、
`classical_counts` とその合計を表示します。リポジトリのルートから実行してください。

```bash
uv run --extra quri python examples/quri_shot_runner.py
```

汎用の `convert_circuit()` は引き続き `Measurement` を拒否します。
測定を含む QURI 回路には、ここで紹介している公開ショットランナーを使用します。
古典ビットへの書き込みと集計の順序は[測定の形式定義](../verification/pair-index/Measurement.lean)を参照してください。

### 推定器と微分ヘルパー

推定器は、選択した精度で QSV の振幅のコピーを保持し、付随する確定済み回路を一度適用します。
準備済みの状態を再利用するのは、同じ状態オブジェクトの場合だけです。
ベクトルをインプレースで変更した場合は、新しいオブジェクトを渡してください。
アダプターは `convert_circuit`、`convert_operator`、明示的なパラメーター束縛用ヘルパー
`convert_parametric_circuit` も提供します。パラメトリック回路の直接実行、Pauli 以外の観測量、
QSV 以外の形式による任意の初期状態入力は、現在の公開アダプター API の対象外です。
CUDA・Vulkan の推定器は `PauliLabel` / `Operator` の Pauli 項を GPU で評価します。
CUDA・Vulkan の通常・理想サンプラーは指定精度で確率を計算し、確率ベクトルをホストに読み戻して抽選や重み付けを行います。

QURI Parts の標準推定器ヘルパーは、CPU・CUDA・Vulkan の `f32` と `f64`、Metal の `f32` で、
`CircuitQuantumState` と `ParametricCircuitQuantumState` 用の基本推定器をラップできます。
`create_general_estimator_from_estimator` は、QURI のブロードキャスト規則と入力順序に従う
通常、パラメトリック、concurrent、concurrent-parametric の各形式を提供します。
concurrent 呼び出しの評価は逐次実行です。このラッパーを通じて、標準のパラメーターシフト勾配、
数値勾配、パラメーターシフト Hessian の各ヘルパーを利用できます。
GPU を使うときは基本推定器にデバイスを明示します。QURI はパラメーター束縛と微分の演算を
ホスト側で行い、回路を指定したデバイスで実行します。利用できないデバイスや未対応の入力は
エラーになります。general・微分ヘルパーには CQS とパラメトリック CQS を使います。
`create_parametric_estimator(base_estimator)` は `ParametricQuantumStateVector` も受け付け、
束縛で得られた QSV を同じ基本推定器で評価します。
基本推定器は `close()` とコンテキストマネージャーを持ちますが、QURI ラッパーに `close()` はなく、
共有インスタンスのスレッド安全性も保証しません。独自の束縛・微分エンジン、
ネイティブの並列実行は、この連携の対象外です。
[ヘルパーの例](../examples/quri_estimator_helpers.py)と
[推定器ヘルパーの形式定義](../verification/pair-index/EstimatorHelpers.lean)を参照してください。

### パラメトリック・サンプリング用ヘルパー

QURI Parts 0.28.0 の標準ヘルパーを使うと、通常または concurrent のサンプラーから
パラメトリックサンプラーを作り、concurrent サンプラーからサンプリング推定器を作れます。
サンプリング推定器は `Estimate` を返します。`.value` はカウントから推定した期待値、
`.error` は統計的な標準誤差です。
QURI Parts 0.28.0 の標準パラメーター、concurrent、サンプリング推定器のヘルパーによる組成は、
CPU・CUDA・Vulkan の `f32` と `f64`、Metal の `f32` で `CircuitQuantumState` と
`ParametricCircuitQuantumState` をサポートします。
既存の `QuantumStateVector` 推定器の経路も、前述の推定器の例のとおり利用できます。
CUDA・Vulkan では、サンプリングと推定器のカウント処理をホスト側で行います。

アダプターは `create_vector_state_sampler`、`create_concurrent_vector_state_sampler`、
`create_vector_ideal_state_sampler` も提供し、CPU・CUDA・Vulkan の `f32` と `f64`、Metal の `f32` で
CQS / QSV を受け付けます。QSV の振幅は選択した精度でコピーし、付随する回路を一度適用します。
呼び出し元の入力は変更しません。QURI の `create_parametric_state_sampler_from_state_sampler` と
`GeneralSampler` は、パラメトリック QSV を含めこれらのファクトリーを組成できます。
これは独立した [サンプラーの実行例](https://uedakoki.github.io/qulomb/ja/quri.html#general-samplers)に従い、
独自のネイティブ並列実行や暗黙のバックエンドフォールバックは行いません。

パラメトリック回路とサンプリング推定器を組み合わせる完全な例は、
[サンプラーヘルパーの例](../examples/quri_sampler_helpers.py)を参照してください。
QURI のサンプル一式は次のコマンドで実行できます。

```bash
uv run --extra quri python examples/quri_sampler.py
uv run --extra quri python examples/quri_sampler_helpers.py
uv run --extra quri python examples/quri_estimator.py
uv run --extra quri python examples/quri_estimator_helpers.py
uv run --extra quri python examples/quri_shot_runner.py
```

### 状態の評価、重なり、ノイズ

`evaluate_state_to_vector(state, device=..., precision=...)` は CQS / QSV を一度評価し、
空の回路を持つ QURI QSV を返します。厳密な重なりとその重み付き和のファクトリーはこの経路を使い、
両方の振幅ベクトル全体をホストへ読み出して、NumPy で重なりの絶対値の二乗を計算します。
CPU・CUDA・Vulkan の `f32` と `f64`、Metal の `f32` を受け付けます。
[重なりの例](../examples/quri_overlap.py)を参照してください。

QURI の `NoiseModel` に対して、密度行列ファクトリーはチャネル作用の平均を厳密に評価し、
確率的ベクトルサンプラーはショットごとに独立したノイズ軌道を抽出します。
両者は 13 種類のチャネルを扱います。途中測定を含む回路や `Permutation` には使えません。
[ノイズの形式定義](../verification/noise-source/Kraus.lean)と[実行例](https://uedakoki.github.io/qulomb/ja/quri.html#measurement-noise)を参照してください。
[密度行列の例](../examples/quri_density_matrix.py)は期待値、カウント、理想重みを示し、
[確率的実行の例](../examples/quri_stochastic_sampler.py)はノイズ付きサンプラーを
QURI のサンプリング推定器と組み合わせます。

```bash
uv run --locked --extra quri python examples/quri_overlap.py
uv run --locked --extra quri python examples/quri_density_matrix.py
uv run --locked --extra quri python examples/quri_stochastic_sampler.py
```

### 小規模な研究ワークフロー

繰り返しのパラメーター更新や、同条件でのサンプリングと密度行列の比較には、
[Apple Silicon ワークフロー](apple_silicon_workflows.md)を参照してください。
再現可能な小規模実行による CPU `f64` の参照、CPU / Metal `f32` の結果、実時間の測定範囲、
統計誤差、状態サイズの推定を含みます。

### 既知の制限

- Metal の `f64`、公開アダプターファクトリーを通した未束縛パラメトリック回路の直接実行、
  QSV に対する general・微分推定器ヘルパーは未対応です。
- `convert_circuit()` は途中測定を受け付けません。測定を含む回路には `create_shot_runner()` を使います。
- 各バックエンドの精度とメモリの制約は[互換性マトリクス](compatibility.md)を参照してください。

## バックエンドを選ぶ

`device` で実行先を1つ選びます。次の例は CPU で量子ビットを反転し、
基底状態 1 の確率が 1 になることを確認します。

```python
from qulomb import CircuitBuilder, Simulator

simulator = Simulator(device="cpu", precision="f32")
state = simulator.run(CircuitBuilder(1).x(0).build())
print(state.probabilities())  # [0. 1.]
```

GPU で試すには、環境に合わせて `"cpu"` を `"metal"`、`"cuda"`、`"vulkan"` のいずれかに
変更します。CUDA と Vulkan では、機器が倍精度に対応していれば `precision="f64"` も選べます。

Apple Silicon の Metal には対応する GPU とランタイムが必要です。
ソースからビルドする場合は[任意の Metal 検証](../CONTRIBUTING.ja.md#任意の-metal-検証)を参照してください。

Linux x86_64 の 0.1.0a4 wheel には CPU・CUDA・Vulkan が含まれます。
0.1.0a3 までの Linux wheel は CPU 専用です。CPU の実行に GPU ドライバーは不要です。
ソースからビルドする場合は [Linux GPU のビルド手順](../CONTRIBUTING.ja.md#linux-で-cudavulkan-を検証する)を参照してください。

- **CUDA** はプロセスから見える CUDA デバイスの 0 番を使います。対応する NVIDIA GPU と
  ドライバーが必要です。`libcuda.so.1`、`libnvidia-ptxjitcompiler.so.1`、NVRTC
  （`libnvrtc.so` と `libnvrtc-builtins.so` の対応版）を実行時に読み込めるようにしてください。
- **Vulkan** は Vulkan ローダー（`libvulkan.so.1`）と GPU ベンダーの ICD を必要とします。
  `vulkaninfo --summary` の物理 GPU の `deviceName` を `QULOMB_VULKAN_ADAPTER` に完全一致で指定します。
  ディスクリート GPU と統合 GPU が対象です。SPIR-V と 64 ビット整数演算が必要で、
  `f64` には `shaderFloat64` も必要です。

```sh
vulkaninfo --summary
export QULOMB_VULKAN_ADAPTER='NVIDIA GeForce RTX 4070 SUPER'
```

上の名前は例です。Python を起動する前に実機の名前に置き換えてください。
一致する GPU がない場合やデバイスを初期化できない場合は `DeviceUnavailableError` になります。
機能を含まないビルドで CUDA や Vulkan を選ぶと `UnsupportedDeviceError`、未対応の精度や機能を
指定すると `UnsupportedCapabilityError` になります。CPU への切り替えや精度の引き下げは行いません。

## 次に読む文書

- [Python API リファレンス](https://uedakoki.github.io/qulomb/ja/api/index.html)
- [形式定義と定理の索引](../verification/README.md)
- [ドキュメント案内](README.md)
