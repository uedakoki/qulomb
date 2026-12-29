(gpu-execution)=
# Run on a GPU

[Install Qulomb with QURI Parts](install.md) to use Metal on Apple Silicon or CUDA or Vulkan on Linux x86_64.
Linux wheels include GPU support starting with 0.1.0a4. Install GPU drivers and runtime libraries separately.

{download}`Download the marimo notebook <qulomb_example_gpu.py>` · {ref}`How to run it <marimo>`

(metal-bell)=
## Sample a Bell state on a GPU

This example selects Metal on macOS. On Linux it selects Vulkan if you set `QULOMB_VULKAN_ADAPTER` as {ref}`described below <linux-gpu>`, and CUDA otherwise.
If the selected GPU is unavailable, the call raises an error.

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

This example shows a run on Linux with CUDA or Vulkan. Counts can differ across devices even with the same seed.

Use `create_vector_estimator(device=device)` to run an estimator on the same GPU.

(linux-gpu)=
## Run with CUDA or Vulkan on Linux

Choose one of the options below in the shell where you start Python or the notebook.
The example handles the choice of backend. Pass `device` explicitly to the Qulomb API.

(cuda)=
### CUDA

The experimental CUDA backend requires an NVIDIA GPU, a compatible driver, the PTX JIT compiler, NVRTC and its built-in libraries.
To select CUDA in this example, unset the Vulkan adapter.

```sh
unset QULOMB_VULKAN_ADAPTER
```

(vulkan)=
### Vulkan

Install the Vulkan loader and the driver (ICD) for your GPU. Replace the name below with the exact `deviceName` of a physical GPU from `vulkaninfo --summary`.

```sh
export QULOMB_VULKAN_ADAPTER='NVIDIA GeForce RTX 4070 SUPER'
```

Vulkan requires SPIR-V and 64-bit integer operations. Double precision also requires `shaderFloat64`.
State vectors support up to 30 qubits on CUDA with `f64` and on Vulkan with either precision. GPU density matrices support up to 15 qubits.
Available memory and device limits may reduce these bounds.

(gpu-errors)=
## Troubleshoot GPU execution

| Error | What to check |
| --- | --- |
| {py:obj}`UnsupportedDeviceError <qulomb.UnsupportedDeviceError>` | Check the spelling of `device`. |
| {py:obj}`DeviceUnavailableError <qulomb.DeviceUnavailableError>` | Check that the process can access the GPU and its runtime. |
| {py:obj}`UnsupportedCapabilityError <qulomb.UnsupportedCapabilityError>` | Check {ref}`device precision support <device-support>`. If you supply an initial state, {ref}`match its array type to the precision <precision-and-initial-state>`. |

(gpu-performance)=
## Compare with CPU execution

Compare the same circuit and precision. Time the first run separately. GPU setup and transfers can dominate small circuits.

{ref}`VQE and noise <reproduce-with-an-installed-wheel>` · [Molecular benchmarks](benchmarks.md)
