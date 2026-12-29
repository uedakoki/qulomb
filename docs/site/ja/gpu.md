(gpu-execution)=
# GPU で実行する

[Qulomb と QURI Parts をインストール](install.md)し、Apple Silicon では Metal、Linux x86_64 では CUDA または Vulkan を使います。
Linux の GPU 機能は 0.1.0a4 以降の wheel に含まれます。GPU ドライバーや実行ライブラリは別途必要です。

{download}`marimo ノートブックをダウンロード <qulomb_example_gpu.py>` · {ref}`実行方法 <marimo>`

(metal-bell)=
## ベル状態を GPU でサンプリングする

この例は macOS では Metal を選びます。Linux では、{ref}`下の手順 <linux-gpu>`で `QULOMB_VULKAN_ADAPTER` を設定すると Vulkan、未設定なら CUDA を選びます。
選択した GPU が使えないときはエラーになります。

```python
import os
import sys

from quri_parts.circuit import QuantumCircuit
from qulomb_quri import create_vector_sampler

device = "metal" if sys.platform == "darwin" else "cuda"
if sys.platform == "linux" and os.environ.get("QULOMB_VULKAN_ADAPTER"):
    device = "vulkan"

circuit = QuantumCircuit(2)
circuit.add_H_gate(0)
circuit.add_CNOT_gate(0, 1)

sampler = create_vector_sampler(device=device, seed=7)
counts = sampler(circuit, 1000)
print(counts)
```

```text
{0: 500, 3: 500}
```

これは Linux の CUDA と Vulkan での出力例です。シードが同じでも、デバイスによって出現回数は変わります。

推定器でも `create_vector_estimator(device=device)` で同じ GPU を指定できます。

(linux-gpu)=
## Linux で CUDA または Vulkan を使う

次のどちらかを選び、ノートブックや Python を起動するシェルで設定します。
環境変数による上の例の分岐は、このサンプル内の処理です。Qulomb の API には `device` を明示します。

(cuda)=
### CUDA

実験的な CUDA バックエンドには、NVIDIA GPU、対応ドライバー、PTX JIT コンパイラ、NVRTC とその組み込みライブラリが必要です。
この例で CUDA を選ぶには、Vulkan の設定を解除します。

```sh
unset QULOMB_VULKAN_ADAPTER
```

(vulkan)=
### Vulkan

Vulkan ローダーと GPU 用のドライバー（ICD）が必要です。`vulkaninfo --summary` で物理 GPU の `deviceName` を調べ、下の名前を完全一致する値に置き換えます。

```sh
export QULOMB_VULKAN_ADAPTER='NVIDIA GeForce RTX 4070 SUPER'
```

Vulkan には SPIR-V と 64 ビット整数演算、倍精度には `shaderFloat64` が必要です。
状態ベクトルの上限は CUDA の `f64` と Vulkan の両精度で 30 量子ビット、密度行列は GPU で 15 量子ビットです。
利用できるメモリやデバイスの制約によっては、それより小さな回路でも実行できません。

(gpu-errors)=
## GPU で実行できないとき

| エラー | 確認すること |
| --- | --- |
| {py:obj}`UnsupportedDeviceError <qulomb.UnsupportedDeviceError>` | `device` のつづりを確認します。 |
| {py:obj}`DeviceUnavailableError <qulomb.DeviceUnavailableError>` | 実行中のプロセスから GPU とランタイムを利用できるか確認します。 |
| {py:obj}`UnsupportedCapabilityError <qulomb.UnsupportedCapabilityError>` | {ref}`デバイスごとの対応精度 <device-support>`を確認します。初期状態を渡す場合は配列の型も{ref}`精度に合わせます <precision-and-initial-state>`。 |

(gpu-performance)=
## CPU と比較する

同じ回路と精度で、初回と 2 回目以降を分けて測定します。小さな回路では GPU の準備や転送に時間がかかります。

{ref}`VQE とノイズ <reproduce-with-an-installed-wheel>` · [分子計算のベンチマーク](benchmarks.md)
