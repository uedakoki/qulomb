(small-apple-silicon-research-workflows)=
# VQE とノイズの計算例

1 量子ビットの計算を CPU で実行し、解析解と比較します。

{download}`marimo ノートブックをダウンロード <qulomb_example_workflows.py>` · {ref}`実行方法 <marimo>`

```sh
uvx --python 3.13 marimo edit --sandbox uv qulomb_example_workflows.py
```

Python で直接実行する場合は[仮想環境](install.md)に以下をインストールします。

```sh
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6' matplotlib
```

実行すると作業ディレクトリの `vqe.svg` または `noise.svg` を上書きします。

(repeated-vqe)=
## VQE によるエネルギーの最小化

ハミルトニアン `Z0 + 0.5 X0` のエネルギーは `cos(theta) + 0.5 sin(theta)` です。π/4 から始め、パラメータシフト法で求めた勾配で角度を更新します。

```python
from contextlib import ExitStack
from math import pi, sqrt

import matplotlib.pyplot as plt
from qulomb_quri import create_vector_estimator
from quri_parts.circuit import LinearMappedParametricQuantumCircuit
from quri_parts.core.estimator import create_general_estimator_from_estimator
from quri_parts.core.estimator.gradient import create_parameter_shift_gradient_estimator
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import ParametricCircuitQuantumState

circuit = LinearMappedParametricQuantumCircuit(1)
angle = circuit.add_parameter("theta")
circuit.add_ParametricRY_gate(0, angle)
state = ParametricCircuitQuantumState(1, circuit)
hamiltonian = Operator({pauli_label("Z0"): 1, pauli_label("X0"): 0.5})
theta = pi / 4
with create_vector_estimator(device="cpu", precision="f32") as base:
    energy = create_general_estimator_from_estimator(base)
    gradient = create_parameter_shift_gradient_estimator(energy.concurrent_parametric_estimator)
    energies = [energy(hamiltonian, state, [theta]).value.real]
    for _ in range(8):
        theta -= 0.4 * gradient(hamiltonian, state, [theta]).values[0].real
        energies.append(energy(hamiltonian, state, [theta]).value.real)
print(f"{energies[0]:.6f}")
print(f"{energies[-1]:.6f}")

with ExitStack() as stack:
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    stack.callback(plt.close, fig)
    steps = range(len(energies))
    ax.plot(steps, energies, "o-", color="#576c00", label="VQE")
    ax.axhline(-sqrt(1.25), ls="--", color="#a23f13", label="Exact minimum")
    ax.set(xlabel="Updates", ylabel="Energy", xticks=steps)
    ax.legend()
    fig.savefig("vqe.svg")
```

```text
1.060660
-1.050890
```

![VQE の更新回数とエネルギー。初回の 1.060660 から 8 回目の −1.050890 まで低下。](../figures/vqe.svg)

8 回目のエネルギーは −1.050890 で、厳密な最小値 `-sqrt(1.25)` との差は約 0.067 です。

(noise-sampling-versus-density)=
## 有限ショットの結果と密度行列を比較する

状態 `1` を確率 0.25 で反転すると、Z の期待値は `0.25 − 0.75 = −0.5` です。128 ショットの標本平均と比較します。

```python
from contextlib import ExitStack

import matplotlib.pyplot as plt
from qulomb_quri import create_density_matrix_estimator, create_stochastic_vector_sampler
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, NoiseModel
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState

circuit = QuantumCircuit(1)
circuit.add_X_gate(0)
state = GeneralCircuitQuantumState(1, circuit)
model = NoiseModel([BitFlipNoise(0.25)])
estimate = create_density_matrix_estimator(model, device="cpu")
z = estimate(pauli_label("Z0"), state).value.real
shots = 128
counts = create_stochastic_vector_sampler(model, device="cpu", seed=7)(circuit, shots)
sample = [counts.get(i, 0) / shots for i in (0, 1)]
print(z)
print(sample[0] - sample[1])

probabilities = [(1 + z) / 2, (1 - z) / 2]
with ExitStack() as stack:
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    stack.callback(plt.close, fig)
    ax.bar([-0.2, 0.8], probabilities, width=0.4, color="#576c00", label="Density matrix")
    bars = ax.bar([0.2, 1.2], sample, width=0.4, color="#a23f13", label=f"{shots} shots")
    ax.bar_label(bars, labels=[f"{counts.get(i, 0)}/{shots}" for i in (0, 1)], padding=3)
    ax.set(xticks=[0, 1], xlabel="Outcome", ylabel="Probability", ylim=(0, 1))
    ax.legend(loc="upper left")
    fig.savefig("noise.svg")
```

```text
-0.5
-0.5625
```

![0 と 1 の理論確率は 25% と 75%。128 回の標本では 28 回と 100 回。](../figures/noise.svg)

標本平均の標準誤差は約 0.077 です。測定時にノイズを加えるには{ref}`読み出しノイズ <measurement-noise>`を使います。

(memory-estimates-and-scope-limits)=
## 必要なメモリ

| `f32` | n 量子ビット | 15 量子ビット |
| --- | --- | --- |
| 状態ベクトル | 8 × 2ⁿ バイト | 256 KiB |
| 密度行列 | 8 × 4ⁿ バイト | 8 GiB |

`f64` では各容量が 2 倍になります。作業領域は別途必要です。

(reproduce-with-an-installed-wheel)=
## GPU と比較する

[GPU の実行環境](gpu.md)を用意し、各例の `device` を `"metal"`、`"cuda"`、`"vulkan"` のいずれかに変更します。CPU と同じ精度で比較してください。

[分子計算のベンチマーク](benchmarks.md)
