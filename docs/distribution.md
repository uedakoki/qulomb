# Wheel installation and supported environments

[Qulomb 0.1.0a1](https://pypi.org/project/qulomb/0.1.0a1/) is a pre-alpha
release. Install it from PyPI on a supported target, or use the
[checkout instructions](user_guide.md#install-a-checkout) for development.

| Wheel target | Supported configuration |
| --- | --- |
| Apple Silicon | arm64, macOS 27.0 baseline, CPU and Metal in the same wheel |
| Linux | x86_64, glibc 2.28 baseline, CPU only |
| Python | CPython 3.12 and 3.13 for the first wheel targets |
| Other platforms | No initial wheel target for Windows, Intel Mac, Linux arm64, or CUDA |

A wheel tag is a loader compatibility claim, not a guarantee that all hosts were
tested. Metal also needs an available Apple GPU and Metal runtime. Qulomb does
not silently fall back to CPU when Metal was requested. Python 3.14 is not part
of the initial QURI evaluation.

## Install from PyPI

In a virtual environment with CPython 3.12 or 3.13, install the published wheel:

```sh
python -m pip install --only-binary=:all: 'qulomb==0.1.0a1'
# With QURI Parts support:
python -m pip install --only-binary=:all: 'qulomb[quri]==0.1.0a1'
```

The macOS deployment baseline is 27.0. CPU and Metal were tested on Apple
Silicon with macOS 27.0.1; the Linux CPU wheels were tested with glibc 2.28
and 2.34.

## Install a local wheel

Use the filename and interpreter minor that match your platform. Verify the
wheel's SHA-256 against the checksum provided with the file. For example, on an
Apple Silicon Mac with a CPython 3.13 wheel:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: ./qulomb-0.1.0a1-cp313-cp313-macosx_27_0_arm64.whl
.venv/bin/python -m pip check
```

For QURI support, install the same local file with the `[quri]` extra. To
reproduce the candidate's QURI setup, pin all three dependencies in the same
install command:

```sh
.venv/bin/python -m pip install --only-binary=:all: \
  './qulomb-0.1.0a1-cp313-cp313-macosx_27_0_arm64.whl[quri]' \
  quri-parts-core==0.28.0 quri-parts-circuit==0.28.0 quri-parts-rust==0.28.0
.venv/bin/python -m pip check
```

On Linux use the matching `manylinux_2_28_x86_64` wheel filename instead. Rust and Nix are not
required to install a compatible wheel.

Start with the [user guide](user_guide.md) or the [small research
workflows](apple_silicon_workflows.md#reproduce-with-an-installed-wheel). The
[compatibility matrix](compatibility.md) lists current API and backend
limits. See [LICENSE](../LICENSE), [NOTICE](../NOTICE) and
[third-party notices](../THIRD_PARTY_NOTICES.txt) for licensing information.
