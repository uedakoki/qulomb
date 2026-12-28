# Qulomb

English | [日本語](https://github.com/uedakoki/qulomb/blob/main/README.ja.md)

Qulomb is a quantum circuit simulator. It uses [CubeCL](https://github.com/tracel-ai/cubecl)
to run on CPUs, Apple Silicon GPUs (Metal), and Linux GPUs (CUDA and Vulkan).
You can also use it with [QURI Parts](https://github.com/QunaSys/quri-parts).

[English guide](https://uedakoki.github.io/qulomb/en/) · [日本語のガイド](https://uedakoki.github.io/qulomb/ja/)

Qulomb is pre-alpha. APIs and performance may change, and API stability is not
guaranteed.

## Install from PyPI

The 0.1.0a4 wheels target standard CPython 3.12 and 3.13. Each Apple Silicon wheel
(macOS 27.0 or later) includes CPU and Metal. Each Linux x86_64 wheel (glibc 2.28
or later) includes CPU, CUDA and Vulkan. Linux wheels through 0.1.0a3 support
CPU only. Python 3.14 is outside the distribution targets for this release.

Check [PyPI](https://pypi.org/project/qulomb/) for a 0.1.0a4 wheel that matches
your platform and Python version. Run one of these commands in a virtual
environment.

```sh
python -m pip install --only-binary=:all: 'qulomb==0.1.0a4'
# With QURI Parts support
python -m pip install --only-binary=:all: 'qulomb[quri]==0.1.0a4'
```

See the [distribution guide](https://github.com/uedakoki/qulomb/blob/main/docs/distribution.md) for supported environments and
installation details.

## Install from a checkout

The [source setup](https://github.com/uedakoki/qulomb/blob/main/CONTRIBUTING.md#prerequisites) uses Git, Rust/rustup, uv,
and a native compiler/linker. uv selects Python 3.13 and installs the locked
development tools; Nix is an optional alternative.

```bash
git clone https://github.com/uedakoki/qulomb.git
cd qulomb
uv python install 3.13
uv sync --locked --all-groups --extra quri
uv run --locked --extra quri python examples/bell_state.py
```

Rust 1.99.1/rustfmt/Clippy are selected by `rust-toolchain.toml`; the CPU MSRV
is 1.95. See [CONTRIBUTING](https://github.com/uedakoki/qulomb/blob/main/CONTRIBUTING.md) for prerequisites, checks, and
rebuilding after native Rust edits. For GPU execution, see
[backend selection and runtime requirements](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#selecting-a-backend).

## CPU quickstart

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
state = Simulator(device="cpu").run(circuit)

print(state.to_numpy())
print(state.probabilities())
```

Qulomb uses little-endian qubit indexing (`q0` is the least-significant bit).
`Simulator(device="cpu")` uses `f32` by default. See the
[user guide](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md) for initial states, shots, precision, error
handling, Metal, and QURI Parts examples.

## Current contract

CPU and Metal support `f32` statevector execution. CPU `f64` and both `f32`
and `f64` on CUDA and Vulkan are experimental. Metal supports `f32` only.
Choose a device explicitly. An unavailable device or precision raises an error.

CPU execution on Linux needs no GPU driver. CUDA requires a compatible NVIDIA
driver and runtime libraries. Vulkan requires a loader and a GPU driver with
an installable client driver (ICD). See the [compatibility matrix](https://github.com/uedakoki/qulomb/blob/main/docs/compatibility.md)
for requirements and limits.

The `quri` extra requires `quri-parts-core`, `quri-parts-circuit` and
`quri-parts-rust` at `>=0.28.0`. The repository locks all three to `0.28.0`.

- [Python API reference](https://uedakoki.github.io/qulomb/en/api/index.html)
- [Generate a local API reference](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md)
- [QURI Parts guide](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts)
- [Examples](https://github.com/uedakoki/qulomb/tree/main/examples/)
- [Reproducible Apple Silicon VQE and noise workflows](https://github.com/uedakoki/qulomb/blob/main/docs/apple_silicon_workflows.md)
- [Documentation map](https://github.com/uedakoki/qulomb/blob/main/docs/README.md)

## Development

Use `just` after the [source setup](https://github.com/uedakoki/qulomb/blob/main/CONTRIBUTING.md#setup-and-build) for repository commands. Common commands are:

```bash
just test       # CPU-safe tests
just check      # normal quality gates
just test-metal # Metal build, diagnostics, and tests when available
```

See [CONTRIBUTING.md](https://github.com/uedakoki/qulomb/blob/main/CONTRIBUTING.md) for contributor and verification rules.

## License

Copyright 2026 UEDA, Koki

Qulomb's original code and documentation are licensed under [Apache-2.0](https://github.com/uedakoki/qulomb/blob/main/LICENSE).
Third-party components retain their own licenses; see [NOTICE](https://github.com/uedakoki/qulomb/blob/main/NOTICE) and
[third-party notices](https://github.com/uedakoki/qulomb/blob/main/THIRD_PARTY_NOTICES.txt).
The distribution-wide license
expression and native redistribution conditions remain under review; these
notices do not certify that all publication conditions have been resolved.

User-facing documentation is edited in Japanese first and translated into English.

Report ordinary bugs and security issues through
[GitHub Issues](https://github.com/uedakoki/qulomb/issues).

[Index of formal definitions and theorems](https://github.com/uedakoki/qulomb/blob/main/verification/README.md) · [Reproduce formal checks](https://github.com/uedakoki/qulomb/blob/main/verification/PUBLIC.md)
