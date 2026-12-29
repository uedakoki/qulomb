(supported-environments)=
# インストール

[Qulomb](https://pypi.org/project/qulomb/) の配布パッケージは CPython 3.12 と 3.13 に対応します。

(platforms)=
## PyPI からインストールできる環境

| OS | アーキテクチャ | デバイス |
| --- | --- | --- |
| macOS 27.0 以上 | Apple Silicon | CPU・[Metal](gpu.md) |
| Linux（glibc 2.28 以上） | x86_64 | CPU・[CUDA・Vulkan](gpu.md) |

Linux の {ref}`CUDA・Vulkan <linux-gpu>` 対応は 0.1.0a4 からです。0.1.0a3 以前の Linux wheel は CPU 専用です。
CPU で実行する場合、GPU ドライバーは不要です。

(install-from-pypi)=
## QURI Parts と一緒に使う

```sh
uv venv --python 3.13
. .venv/bin/activate
uv pip install --upgrade 'qulomb[quri]' 'numpy<2.6'
```

NumPy 2.6 では、uv が Python 3.12 と 3.13 に未対応の古い Numba を選ぶことがあります。
pip の場合は `python -m pip install --upgrade 'qulomb[quri]' 'numpy<2.6'` を使います。

(install-standalone)=
## Qulomb を単体で使う

`uv pip install --upgrade qulomb` で [Python API](guide.md) を利用できます。

(marimo)=
## marimo で実行例を編集する

ダウンロードしたノートブックの保存先で実行します。ファイル名は例に合わせて変更してください。

```sh
uvx --python 3.13 marimo edit --sandbox uv qulomb_example_quickstart.py
```

クイックスタートは CPU で動きます。GPU の例を開く前に[実行環境](gpu.md)を確認してください。
