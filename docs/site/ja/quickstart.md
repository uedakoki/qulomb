(quickstart)=
# クイックスタート

[仮想環境](install.md)に Qulomb と QURI Parts をインストールします。

```sh
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6'
```

{download}`marimo ノートブックをダウンロード <qulomb_example_quickstart.py>` · {ref}`実行方法 <marimo>`

(first-circuit)=
## ベル状態を測定する

ベル状態を 1,000 回測定し、Z₀Z₁ の期待値を求めます。

[GPU](gpu.md) を使う場合は、サンプラーと推定器の両方で同じデバイスを指定します。

```python
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import pauli_label
from quri_parts.core.sampling import Sampler
from quri_parts.core.state import GeneralCircuitQuantumState
from qulomb_quri import create_vector_estimator, create_vector_sampler

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)

sampler: Sampler = create_vector_sampler(device="cpu", seed=7)
print(sampler(circuit, 1000))

state = GeneralCircuitQuantumState(circuit.qubit_count, circuit)
with create_vector_estimator(device="cpu") as estimator:
    result = estimator(pauli_label("Z0 Z1"), state)
    print(round(result.value.real, 5))
```

```text
{0: 514, 3: 486}
1.0
```

`00`（キー 0）と `11`（キー 3）の確率は各 1/2 です。出現回数の合計は 1,000 回です。

![ベル対の回路と確率分布。量子ビット 0 に H、続いて 0 から 1 に制御 X。00 と 11 が各 50%。](../figures/bell.svg)

どちらも Z₀Z₁ の固有値は +1 です。状態ベクトルから求めた期待値は測定回数に依存しません。

(use-your-circuit)=
## 手元の回路を使う

パラメータを確定した回路を `circuit` に指定し、演算子を回路の幅に合わせます。測定ゲートがある場合は{ref}`ショットランナー <native-quri-shot-runner>`を使います。

(next-steps)=
## 次に試すこと

{ref}`Qulacs からの移行 <migrate-from-qulacs>` · [GPU](gpu.md) · [QURI Parts](quri.md) · [VQE とノイズ](workflows.md)
