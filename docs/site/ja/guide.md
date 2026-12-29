(build-a-cpu-circuit)=
# Qulomb の Python API を直接使う

{ref}`Qulomb 単体 <install-standalone>`でベル状態を作り、各基底の確率を求めます。

{download}`marimo ノートブックをダウンロード <qulomb_example_guide.py>` · {ref}`実行方法 <marimo>`

この例は CPU で実行します。[GPU の選択方法](gpu.md)も参照してください。

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
state = Simulator(device="cpu").run(circuit)
print([round(float(p), 5) for p in state.probabilities()])
```

```text
[0.5, 0.0, 0.0, 0.5]
```

`probabilities()` は `00`、`01`、`10`、`11` の順に確率を返します。

`build()` で確定した回路は再利用できます。{py:obj}`StateVector <qulomb.StateVector>` の複素振幅は `to_numpy()` でコピー、`to_numpy_view()` で読み取り専用ビューを取得できます。

(sampling-and-measurements)=
## 量子ビットを測定して回数を数える

測定を含む回路は `run_shots()` で実行します。各ショットは全ビット 0 から始まり、測定後のゲートは測定結果に応じた状態に作用します。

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

次は `01` を作り、古典ビットの書き込み先を入れ替えます。

```python
from qulomb import CircuitBuilder, Simulator

builder = CircuitBuilder(2, n_clbits=2)
circuit = builder.x(0).measure([0, 1], [1, 0]).build()
print(Simulator(device="cpu").run_shots(circuit, shots=8, seed=7))
```

```text
{2: 8}
```

キーは古典レジスタの最終値、値は出現回数です。

(bit-order)=
## ビット順を読む

ビット 0 が最下位です。上の例では `q1 q0 = 01` を `c1 c0 = 10`（キー 2）に写します。未書き込みのビットは 0、複数回書き込んだビットは最後の値です。

0 ショットなら `{}`、正のショット数で測定がなければ `{0: shots}` です。最終状態の抽選には{ref}`QURI のサンプラー <standard-and-ideal>`を使います。

(precision-and-initial-state)=
## 精度と初期状態を選ぶ

`initial_state` は既定で全ビット 0 です。基底番号（0 以上 `2**n` 未満）または長さ `2**n` の有限かつ正規化済みの 1 次元配列を指定できます。
`f32` には `numpy.complex64`、`f64` には `numpy.complex128` を使います。

この配列は `initial_state=1`（`01`）と同じです。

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
## バックエンドを選ぶ

`Simulator(device="cpu", precision="f64")` で CPU の倍精度を使えます。{ref}`デバイス別の対応精度 <device-support>`を参照してください。

(where-to-look-next)=
## 次に読むページ

[QURI Parts](quri.md) · {ref}`ゲート一覧 <gatekind-coverage>` · {py:obj}`Simulator <qulomb.Simulator>`
