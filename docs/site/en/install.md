(supported-environments)=
# Installation

[Qulomb](https://pypi.org/project/qulomb/) has wheels for CPython 3.12 and 3.13.

(platforms)=
## Platforms with PyPI wheels

| OS | Architecture | Devices |
| --- | --- | --- |
| macOS 27.0 or later | Apple Silicon | CPU and [Metal](gpu.md) |
| Linux with glibc 2.28 or later | x86_64 | CPU, [CUDA and Vulkan](gpu.md) |

The Linux wheel includes {ref}`CUDA and Vulkan <linux-gpu>` starting with 0.1.0a4. Earlier Linux wheels support only the CPU.
CPU execution requires no GPU driver.

(install-from-pypi)=
## Install with QURI Parts

```sh
uv venv --python 3.13
. .venv/bin/activate
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6'
```

With NumPy 2.6, uv may select an older Numba release that does not support Python 3.12 or 3.13.
With pip, use `python -m pip install --upgrade 'qulomb[quri]' 'numpy<2.6'`.

(install-standalone)=
## Install Qulomb on its own

Install the [Python API](guide.md) with `uv pip install --upgrade qulomb`.

(marimo)=
## Edit examples in marimo

Run this in the download directory, substituting your notebook filename.

```sh
uvx --python 3.13 marimo edit --sandbox uv qulomb_example_quickstart.py
```

The quickstart runs on the CPU. Check the [GPU requirements](gpu.md) before opening the GPU example.
