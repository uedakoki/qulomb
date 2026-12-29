(quri-parts)=
# Qulomb を QURI Parts のバックエンドとして使う

[クイックスタート](quickstart.md) · {ref}`Qulacs からの移行 <migrate-from-qulacs>` · [対応表](compatibility.md)

{download}`marimo ノートブックをダウンロード <qulomb_example_quri.py>` · {ref}`実行方法 <marimo>`

| 目的 | API | 戻り値 |
| --- | --- | --- |
| 基底状態のサンプリング | {py:obj}`標準サンプラー <qulomb_quri.create_vector_sampler>` | 基底状態ごとの出現回数（整数） |
| 出現回数の期待値の計算 | {py:obj}`ideal サンプラー <qulomb_quri.create_vector_ideal_sampler>` | 確率 × ショット数（小数を含む） |
| 古典レジスタの読み出し | {py:obj}`ネイティブショットランナー <qulomb_quri.create_shot_runner>` | 明示的な測定後の古典レジスタの値と出現回数 |
| パウリ演算子の期待値計算 | {py:obj}`推定器 <qulomb_quri.create_vector_estimator>` | `.value` に期待値を持つ `ExactEstimate` |

(migrate-from-qulacs)=
## quri-parts-qulacs からの移行

回路・状態・演算子はそのまま使い、サンプラーと推定器を差し替えます。

```diff
 from quri_parts.circuit import QuantumCircuit
 from quri_parts.core.operator import pauli_label
 from quri_parts.core.state import GeneralCircuitQuantumState
-from quri_parts.qulacs.estimator import create_qulacs_vector_estimator
-from quri_parts.qulacs.sampler import create_qulacs_vector_sampler
+from qulomb_quri import create_vector_estimator, create_vector_sampler

 circuit = QuantumCircuit(2)
 circuit.add_H_gate(0)
 circuit.add_CNOT_gate(0, 1)
 state = GeneralCircuitQuantumState(2, circuit)
 operator = pauli_label("Z0 Z1")

-sampler = create_qulacs_vector_sampler(random_seed=7)
+sampler = create_vector_sampler(device="cpu", seed=7)
 counts = sampler(circuit, 1000)

-estimator = create_qulacs_vector_estimator()
-result = estimator(operator, state)
+with create_vector_estimator(device="cpu") as estimator:
+    result = estimator(operator, state)

 print(counts)
 print(round(result.value.real, 5))
```

同じシードでも、バックエンドによって出現回数は変わります。

推定器は `with` 内で再利用でき、ブロックを抜けると状態を解放します。

(standard-and-ideal)=
## 出現回数と期待回数

```python
from qulomb_quri import create_vector_ideal_sampler, create_vector_sampler
from quri_parts.circuit import QuantumCircuit

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)
sample = create_vector_sampler(device="cpu", seed=7)(circuit, 9)
ideal = create_vector_ideal_sampler(device="cpu")(circuit, 9)
print(sum(sample.values()), set(sample) <= {0, 3})
print([round(ideal[k], 5) for k in (0, 3)])
```

```text
9 True
[4.5, 4.5]
```

標準版は 9 回の抽選結果を、理想版は `00` と `11` の期待回数（各 4.5 回）を返します。0 ショットではどちらも `{}` です。

乱数列を再現するには、同じシードでサンプラーを作り直し、同じ順で呼び出します。

CUDA と Vulkan の通常・理想サンプラーは指定した精度で確率を計算します。確率ベクトルをホストに読み戻し、抽選や重み付けを行います。

(batch-sampling)=
## 複数の回路をまとめて渡す

```python
from quri_parts.circuit import QuantumCircuit
from qulomb_quri import create_concurrent_vector_sampler

zero = QuantumCircuit(1)
one = QuantumCircuit(1)
one.add_X_gate(0)
sample = create_concurrent_vector_sampler(device="cpu", seed=7)
print(sample([(zero, 4), (one, 8)]))
```

```text
[{0: 4}, {1: 8}]
```

回路とショット数の組を入力順に処理します。空入力では `[]` を返します。

(native-quri-shot-runner)=
## 測定を含む回路を実行する

`Measurement` を含む回路には `create_shot_runner` を使います。

```python
from qulomb_quri import create_shot_runner
from quri_parts.circuit import QuantumCircuit

circuit = QuantumCircuit(1, 2)
circuit.add_X_gate(0)
circuit.measure(0, 1)
runner = create_shot_runner(device="cpu")
print(runner(circuit, 8, seed=7).classical_counts)
```

```text
{2: 8}
```

古典ビット 1 に書き込むので、`classical_counts` のキーは `10`（整数 2）です。{ref}`ビット順 <bit-order>`も参照してください。

(parametric-and-sampling-helpers)=
## パウリ演算子の期待値を求める

```python
from qulomb_quri import create_vector_estimator
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)
state = GeneralCircuitQuantumState(2, circuit)
with create_vector_estimator(device="cpu") as estimate:
    print(round(estimate(pauli_label("Z0 Z1"), state).value.real, 5))
```

```text
1.0
```

`.value` は期待値、`.error` は統計誤差です。丸め誤差は含みません。

同じ状態オブジェクトでは計算済みの状態を再利用します。初期振幅を変えたら新しいオブジェクトを渡します。

(bind-parameters)=
## 回路のパラメータを指定する

{py:obj}`convert_parametric_circuit <qulomb_quri.convert_parametric_circuit>` に回路と登録順の有限な実数列を渡すと、固定回路が得られます。

(state-evaluation-overlap-and-noise)=
## 状態ベクトル・重なり・ノイズ

- {py:obj}`evaluate_state_to_vector <qulomb_quri.evaluate_state_to_vector>` は回路適用後の状態ベクトルを返します。
- {py:obj}`create_vector_overlap_estimator <qulomb_quri.create_vector_overlap_estimator>` は同じ幅の 2 状態から内積の絶対値の二乗を求めます。
- 密度行列から{py:obj}`期待値 <qulomb_quri.create_density_matrix_estimator>`や{py:obj}`出現回数 <qulomb_quri.create_density_matrix_sampler>`を求めます。{py:obj}`確率的軌道 <qulomb_quri.create_stochastic_vector_sampler>`はショットごとにノイズを抽選します。

(measurement-noise)=
## MeasurementNoise の対象

読み出し時に指定ビットを必ず反転します。各行は対象ビット、密度行列の結果、確率的軌道の結果の順です。

```python
from qulomb_quri import create_density_matrix_sampler, create_stochastic_vector_sampler
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, MeasurementNoise, NoiseModel

circuit = QuantumCircuit(2)
for targets in ([0], [1], []):
    noise = MeasurementNoise([BitFlipNoise(1.0)], qubit_indices=targets)
    model = NoiseModel([noise])
    density = create_density_matrix_sampler(model, device="cpu", seed=7)
    vector = create_stochastic_vector_sampler(model, device="cpu", seed=7)
    print(targets, density(circuit, 8), vector(circuit, 8))
```

```text
[0] {1: 8} {1: 8}
[1] {2: 8} {2: 8}
[] {3: 8} {3: 8}
```

空のリスト `[]` は全量子ビットを指定します。

(quri-jobs)=
## 回路の相互変換と同期ジョブ

`convert_gate` でゲートを追加し、`circuit_from_qulomb` で QURI Parts の回路に戻します。`sample` は完了済みのジョブを返します。

固定回路を `circuit_from_qulomb` で変換し、`convert_circuit` で戻すと、未使用の古典ビットも含めて量子ビット数と古典ビット数が保たれます。`convert_circuit` は入力に `cbit_count` がない場合、古典ビット数を 0 とします。

```python
from quri_parts.circuit import CNOT, X
from qulomb import CircuitBuilder
from qulomb_quri import QulombSamplingBackend, circuit_from_qulomb, convert_gate

builder = CircuitBuilder(3)
convert_gate(X(0), builder)
convert_gate(CNOT(0, 2), builder)
circuit = circuit_from_qulomb(builder.build())
backend = QulombSamplingBackend(device="cpu", seed=7)
job = backend.sample(circuit, 10)
print(dict(job.result().counts))
```

```text
{5: 10}
```

(reuse-circuits)=
## 回路を再利用する

`compile_circuit` で変換した回路を複数の計算に使えます。`get_marginal_probability` は指定ビットに一致する確率を合計します。

```python
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState
from qulomb_quri import (
    compile_circuit,
    create_general_vector_estimator,
    create_general_vector_sampler,
    get_marginal_probability,
    run_circuit,
)

circuit = QuantumCircuit(2)
circuit.add_X_gate(1)
fixed = compile_circuit(circuit)
state = GeneralCircuitQuantumState(2, fixed)
sample = create_general_vector_sampler(device="cpu", seed=7)
print(sample(fixed, 10))
with create_general_vector_estimator(device="cpu") as estimate:
    print(estimate(pauli_label("Z1"), state).value.real)
vector = run_circuit(fixed, [1, 0, 0, 0], device="cpu")
print(get_marginal_probability(vector, {1: 1}))
```

```text
{2: 10}
-1.0
1.0
```

パラメータ付き回路は `plan = compile_parametric_circuit(circuit)` で変換します。
`plan.bind(values)` は Qulomb 回路、`plan.bind_parameters(values)` は QURI Parts の固定回路を返します。

(general-samplers)=
## 回路と状態を受け付ける汎用サンプラー

密度行列と確率的軌道には第 1 引数で `NoiseModel` を渡します。

| 実行方式 | 通常 | 理想 |
| --- | --- | --- |
| 状態ベクトル | `create_general_vector_sampler` | `create_general_vector_ideal_sampler` |
| 密度行列 | `create_general_density_matrix_sampler` | `create_general_density_matrix_ideal_sampler` |
| 確率的軌道 | `create_general_stochastic_vector_sampler` | なし |

一括推定には `create_concurrent_vector_estimator` を使います。演算子と状態を同じ位置で組み合わせ、一方が 1 件なら全件に適用します。

QURI VM では `qulomb_quri.vm.QulombSimulator` を `VM` の `logical_circuit_simulator` に渡します。

(small-research-workflows)=
## 計算例

{ref}`ノイズ <noise-sampling-versus-density>` · {ref}`VQE <repeated-vqe>` · [分子計算](benchmarks.md)

(known-limitations)=
## 入力とデバイスの制約

汎用推定器と微分ヘルパーには回路状態を、`QuantumStateVector` には基本推定器を使います。{ref}`デバイス別の制約 <device-support>`も確認してください。
