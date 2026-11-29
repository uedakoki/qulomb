# Qulomb ユーザーガイド

[English](user_guide.md) | 日本語

このガイドでは、サポートしている Python と QURI Parts の使い方を紹介します。
対応範囲は[互換性マトリクス](compatibility.md)にまとめています。

ビルド済みの CPU + Metal wheel は[wheel のインストールとサポート方針](distribution.md)に従ってください。
PyPI 公開は準備中です。リポジトリでの開発には引き続き Python 3.13 を使用します。

## リポジトリからインストールする

Qulomb はプレアルファ段階で、まだ wheel を公開していません。リポジトリを取得して使います。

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

extra は `quri-parts-core`、`quri-parts-circuit`、`quri-parts-rust` の `>=0.27.0` を要求し、
現在の `uv.lock` は3つとも `0.27.0` に解決します。`--locked` を使うと同じ解決を再現できます。
テストと CI の結果は実際に検証したバージョンとバックエンドを示しており、依存バージョン範囲は
将来のすべてのバージョンでの動作保証ではありません。生成ゲートカタログの固定された 0.25.1 の来歴は、
これらの依存関係とは独立に保持します。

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
ビルダーは、[Python API リファレンス](api_reference.md)と
[互換性マトリクス](compatibility.md)のゲート一覧に記載された
現在の 21 種類のゲートをサポートしています。

より長い例は、リポジトリに含まれるスクリプトをルートから実行して確認できます。

```bash
uv run python examples/bell_state.py
uv run python examples/ghz_state.py
```

## 精度と初期状態

既定の精度は `f32` です。CPU の `f64` は、CPU 専用の実験的な機能です。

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

CPU は `f32` に対して `complex64`、`f64` に対して `complex128` を受け付けます。
Metal はランタイムが利用可能な場合に `f32` / `complex64` を受け付けます。
形状、dtype、正規化、有限性、基底インデックスの範囲に不正がある入力は、公開 API の境界で拒否します。
完全な条件は [Python API](user_guide.ja.md#精度と初期状態) と
[エラーモデル](user_guide.ja.md#バックエンドを選ぶ)を参照してください。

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
これらの入力は CPU `f32` / `f64`、Metal `f32`、実験的な CUDA `f32` で利用できます。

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
結果、順序、検証、バックエンドの適用範囲は
[QURI アダプター仕様](user_guide.ja.md#ネイティブ-quri-ショットランナー)を参照してください。

推定器は、選択した精度で QSV の振幅のコピーを保持し、付随する確定済み回路を一度適用します。
準備済みの状態を再利用するのは、同じ状態オブジェクトの場合だけです。
ベクトルをインプレースで変更した場合は、新しいオブジェクトを渡してください。
アダプターは `convert_circuit`、`convert_operator`、明示的なパラメーター束縛用ヘルパー
`convert_parametric_circuit` も提供します。パラメトリック回路の直接実行、Pauli 以外の観測量、
QSV 以外の形式による任意の初期状態入力は、現在の公開アダプター API の対象外です。
CUDA `f32` の推定器は、CQS / QSV と `PauliLabel` / `Operator` の
`X` / `Y` / `Z` 項の組み合わせに限り、ネイティブの汎用 Pauli リダクションを通じて
実験的にサポートしています。CUDA `f32` のサンプラーと理想サンプラーはネイティブ実行経路を使用し、
ホスト側でのサンプリングや重み付けに必要なプライベートの確率ベクトルだけを実体化します。
CUDA `f64`、CQS / QSV 以外の状態型、未対応または新規のゲートペイロードを使った要求は未対応です。未対応の要求は明示的に失敗し、CPU、Metal、参照シミュレーターへは
フォールバックしません。

QURI Parts の標準推定器ヘルパーは、CPU `f32` / `f64`、Metal `f32`、実験的な CUDA `f32` で、
`CircuitQuantumState` と `ParametricCircuitQuantumState` 用の基本推定器をラップできます。
`create_general_estimator_from_estimator` は、QURI のブロードキャスト規則と入力順序に従う
通常、パラメトリック、concurrent、concurrent-parametric の各形式を提供します。
concurrent 呼び出しの評価は逐次実行です。このラッパーを通じて、標準のパラメーターシフト勾配、
数値勾配、パラメーターシフト Hessian の各ヘルパーを利用できます。
CUDA では CUDA の基本推定器を明示的に選択してください。QURI はパラメーター束縛と微分の演算を
ホスト側で行い、回路シミュレーションは CUDA 上で実行します。
CUDA が利用できない場合、ゲートや入力が未対応の場合、実行に失敗した場合のエラーは、
CPU、Metal、参照実装にフォールバックせずラッパーを通じて伝播します。
CUDA の general・微分ヘルパーによる組成は CQS とパラメトリック CQS に限定されます。
別途、QURI の `create_parametric_estimator(base_estimator)` は `ParametricQuantumStateVector` を受け付けます。
束縛によって QSV を生成し、実験的な CUDA `f32` を含め同じ基本推定器で評価します。
general・微分ヘルパーを通した QSV の組成と CUDA `f64` は対象外です。
基本推定器は `close()` とコンテキストマネージャーを持ちますが、QURI ラッパーに `close()` はなく、
共有インスタンスのスレッド安全性も保証しません。独自の束縛・微分エンジン、
ネイティブの並列実行は、この連携の対象外です。
[ヘルパーの例](../examples/quri_estimator_helpers.py)と
[推定器ヘルパーの仕様](user_guide.ja.md#quri-parts)を参照してください。

### パラメトリック・サンプリング用ヘルパー

QURI Parts 0.27.0 の標準ヘルパーを使うと、通常または concurrent のサンプラーから
パラメトリックサンプラーを作り、concurrent サンプラーからサンプリング推定器を作れます。
サンプリング推定器は `Estimate` を返します。`.value` はカウントから推定した期待値、
`.error` は統計的な標準誤差です。
QURI Parts 0.27.0 の標準パラメーター、concurrent、サンプリング推定器のヘルパーによる組成は、
CPU `f32` / `f64`、Metal `f32`、CUDA `f32` の `CircuitQuantumState` と
`ParametricCircuitQuantumState` をサポートします。
既存の `QuantumStateVector` 推定器の経路も、前述の推定器の例のとおり利用できます。
CUDA の標準・理想サンプラーの実行とヘルパー組成は、明示的な f32 確率ブリッジを使用し、
サンプリングと推定器のカウント処理はホスト側で行います。

アダプターは `create_vector_state_sampler`、`create_concurrent_vector_state_sampler`、
`create_vector_ideal_state_sampler` も提供し、CPU `f32` / `f64`、Metal `f32`、CUDA `f32` の
CQS / QSV を受け付けます。QSV の振幅は選択した精度でコピーし、付随する回路を一度適用します。
呼び出し元の入力は変更しません。QURI の `create_parametric_state_sampler_from_state_sampler` と
`GeneralSampler` は、パラメトリック QSV を含めこれらのファクトリーを組成できます。
これは独立した [StateSampler 仕様](user_guide.ja.md#quri-parts)に従い、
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
CPU `f32` / `f64`、Metal `f32`、実験的な CUDA `f32` を受け付けます。
[重なりの例](../examples/quri_overlap.py)を参照してください。

QURI の `NoiseModel` に対して、密度行列ファクトリーはチャネル作用の平均を厳密に評価し、
確率的ベクトルサンプラーはショットごとに独立したノイズ軌道を抽出します。
両者は[ノイズ仕様](user_guide.ja.md#状態の評価重なりノイズ)の13チャネルと3つの標準配置を扱います。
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
統計誤差、状態サイズの推定を含みます。Qulomb はまだ PyPI では配布していません。

### 既知の制限

- 公開済みの QURI Parts 0.27.0 はリゾルバー内で空でない `MeasurementNoise.qubit_indices` を
  失うため、このセレクターが終端の flush で全量子ビットに作用する場合があります。
  どちらのノイズ経路も空でないセレクターの一致は保証しません。空・全量子ビットのセレクターと
  他の配置は引き続き検証対象です。上の例は `BitFlipNoise` を使ってこの制限を避けています。
  空でない selector に依存する前に、上流 resolver の挙動を確認してください。
  Qulomb はセレクターを修復せず、未リリースの依存関係にも置き換えません。
- Metal / CUDA の `f64`、公開アダプターファクトリーを通した未束縛パラメトリック回路の直接実行、
  QSV に対する general・微分推定器ヘルパーは未対応です。
- バックエンドの利用可否はビルドとホストに依存します。
  [互換性マトリクス](compatibility.md)は成熟度をランタイムの証拠と分けて記録しており、
  これらの例は GPU が利用できることを主張しません。

## バックエンドを選ぶ

バックエンドは明示的に選択します。

```python
from qulomb import Simulator

cpu = Simulator(device="cpu")
metal = Simulator(device="metal")
cuda = Simulator(device="cuda", precision="f32")
```

明示的な Metal ソースビルドとランタイム確認は、
[任意の Metal 検証](../CONTRIBUTING.ja.md#任意の-metal-検証)に従ってください。

CPU は移植性のある開発用の実行経路です。Metal は Apple Silicon 向けの正式なバックエンドですが、
ビルドやホストによっては利用できません。CUDA `f32` の状態ベクトル実行は実験的な機能であり、
CUDA feature を有効にしてビルドしたネイティブ拡張でのみ受け付けます。
既知のバックエンドが利用できない場合は `DeviceUnavailableError` を送出し、
未対応のデバイスや機能には対応する構造化エラーを送出します。
明示的に指定したバックエンドを、暗黙に別のデバイスへ変更することはありません。

現在の成熟度と環境の状態は[互換性マトリクス](compatibility.md)、
エラーの優先順位と対応関係は[エラーモデル](user_guide.ja.md#バックエンドを選ぶ)を参照してください。

## 次に読む文書

- [Python API リファレンス](api_reference.md)
- [ドキュメント案内](README.md)
