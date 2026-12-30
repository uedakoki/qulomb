# wheel のインストールと対応環境

[English](#wheel-installation-and-supported-environments)

[Qulomb](https://pypi.org/project/qulomb/) 0.1.0a4 は開発中のプレビュー版です。
通常の CPython 3.12 または 3.13 の仮想環境を使います。対応する wheel があれば Rust や Nix は不要です。

| OS とアーキテクチャ | 同じ wheel で使えるデバイス |
| --- | --- |
| macOS 27.0 以上、Apple Silicon（arm64） | CPU、Metal |
| Linux、glibc 2.28 以上、x86_64 | CPU、CUDA、Vulkan |

Linux ではシステムの `libstdc++.so.6` が必要です。0.1.0a3 以前の Linux wheel は CPU 専用です。
CPU での実行には GPU ドライバーは不要です。GPU を指定して初期化できない場合はエラーになります。
Windows、Intel Mac、Linux arm64、Python 3.14 向けの wheel は提供していません。

- Metal には Apple GPU と Metal ランタイムが必要です。
- CUDA には対応する NVIDIA GPU とドライバー、PTX JIT コンパイラ、NVRTC とその組み込みライブラリが必要です。
- Vulkan にはローダーとドライバー（ICD）が必要です。`vulkaninfo --summary` の
  `deviceName` を `QULOMB_VULKAN_ADAPTER` に指定します。

[GPU の実行手順](https://uedakoki.github.io/qulomb/ja/gpu.html)と[対応表](compatibility.md)でデバイスと精度の条件を確認してください。

## PyPI からインストールする

Qulomb 0.1.0a4 を QURI Parts と一緒にインストールし、依存関係を確認します。

```sh
python -m pip install --only-binary=:all: 'qulomb[quri]==0.1.0a4'
python -m pip check
```

Qulomb 単体で使う場合は `'qulomb==0.1.0a4'` を指定します。QURI Parts は 0.28.0 以上が必要です。
`Permutation` など[ゲートごとの条件](quri_gate_compatibility.md)も確認してください。
インストール後は[ユーザーガイド](user_guide.ja.md)に進みます。

## 手元の wheel をインストールする

Python の版と環境に対応するファイルを選び、配布元が示す SHA-256 と照合してからインストールします。
たとえば Linux x86_64 で CPython 3.13 の場合は次を実行します。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: \
  './qulomb-0.1.0a4-cp313-cp313-manylinux_2_28_x86_64.whl[quri]'
.venv/bin/python -m pip check
```

Apple Silicon では `macosx_27_0_arm64` のファイルを使います。
ソースからの導入方法は[開発への参加](../CONTRIBUTING.ja.md)を参照してください。

# Wheel installation and supported environments

[Qulomb](https://pypi.org/project/qulomb/) 0.1.0a4 is a pre-alpha release.
Use a virtual environment with a standard CPython 3.12 or 3.13 build.
Installing a compatible wheel requires neither Rust nor Nix.

| Platform | Devices in the same wheel |
| --- | --- |
| macOS 27.0 or later, Apple Silicon (arm64) | CPU, Metal |
| Linux with glibc 2.28 or later, x86_64 | CPU, CUDA, Vulkan |

Linux requires the system `libstdc++.so.6`. Linux wheels up to 0.1.0a3 support CPU only.
CPU execution needs no GPU driver. Requesting a GPU that cannot initialize raises an error.
There are no wheels for Windows, Intel Macs, Linux arm64, or Python 3.14.

- Metal requires an Apple GPU and the Metal runtime.
- CUDA requires a supported NVIDIA GPU, its driver, the PTX JIT compiler, NVRTC and its built-in libraries.
- Vulkan requires a loader and a driver (ICD). Set `QULOMB_VULKAN_ADAPTER` to the
  exact `deviceName` from `vulkaninfo --summary`.

Check the [GPU guide](https://uedakoki.github.io/qulomb/en/gpu.html) and
[compatibility matrix](compatibility.md) for device and precision requirements.

## Install from PyPI

Install Qulomb 0.1.0a4 with QURI Parts and check the installed dependencies.

```sh
python -m pip install --only-binary=:all: 'qulomb[quri]==0.1.0a4'
python -m pip check
```

For standalone use, specify `'qulomb==0.1.0a4'`. The extra requires QURI Parts 0.28.0 or newer.
Check [gate-specific requirements](quri_gate_compatibility.md) for gates such as `Permutation`.
Continue with the [user guide](user_guide.md).

## Install a local wheel

Choose a file that matches the interpreter and platform. Verify its SHA-256 against
the checksum from the distributor. For CPython 3.13 on Linux x86_64, run the following.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: \
  './qulomb-0.1.0a4-cp313-cp313-manylinux_2_28_x86_64.whl[quri]'
.venv/bin/python -m pip check
```

On Apple Silicon, use the corresponding `macosx_27_0_arm64` file.
See [Contributing](../CONTRIBUTING.md) for source builds and the
[Apple Silicon workflows](apple_silicon_workflows.md#reproduce-with-an-installed-wheel) for examples.

ライセンス / Licensing · [LICENSE](../LICENSE) · [NOTICE](../NOTICE) · [Third-party notices](../THIRD_PARTY_NOTICES.txt)

## 0.1.0a5 の配布方法

0.1.0a5 は、0.1.0a4 で実機検証した4本の wheel から、版番号、QURI 連携の依存宣言、
説明文とファイル一覧を更新します。Python コード、ネイティブ拡張、ライセンスは同一です。
CI は各ファイルの内容と属性を照合し、両 OS の Python 3.12・3.13 で新しい wheel を
インストールして CPU 上で QURI Parts の回路を実行します。GPU の検証記録は 0.1.0a4 のものです。

## How 0.1.0a5 is packaged

Version 0.1.0a5 updates the version, QURI dependency declaration, description and file
records of the four GPU-tested 0.1.0a4 wheels. Python code, native extensions and licenses
are unchanged. CI verifies file contents and modes, installs each new wheel on Python
3.12 and 3.13 on both platforms, and runs a QURI Parts circuit on the CPU. GPU test
evidence comes from 0.1.0a4.
