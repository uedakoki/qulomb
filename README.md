# Qulomb

English | [日本語](https://github.com/uedakoki/qulomb/blob/main/README.ja.md)

Qulomb is an experimental, portable GPU statevector simulator for quantum circuits,
with Apple Silicon / Metal as its first evaluation target. It uses
[CubeCL](https://github.com/tracel-ai/cubecl) for backend portability and
provides an optional [QURI Parts](https://github.com/QunaSys/quri-parts)
adapter. The goal is to explore GPU simulation without requiring CUDA, using
explicit backend selection rather than a promise of support on every CubeCL target.

Qulomb is pre-alpha. APIs and performance may change, and API stability is not
guaranteed.

## Install from PyPI

[Qulomb 0.1.0a1](https://pypi.org/project/qulomb/0.1.0a1/) provides wheels for
CPython 3.12 and 3.13 on Apple Silicon (macOS 27.0 minimum, CPU and Metal)
and Linux x86_64 (glibc 2.28 minimum, CPU only). CPU and Metal were tested
on macOS 27.0.1. Python 3.14 is not part of this release.

In a virtual environment with a supported Python version:

```sh
python -m pip install 'qulomb==0.1.0a1'
# With QURI Parts support:
python -m pip install 'qulomb[quri]==0.1.0a1'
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
remains 1.85. See [CONTRIBUTING](https://github.com/uedakoki/qulomb/blob/main/CONTRIBUTING.md) for prerequisites, checks, and
rebuilding after native Rust edits, and the
[checkout instructions](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#install-a-checkout) for explicit Metal.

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

The [compatibility matrix](https://github.com/uedakoki/qulomb/blob/main/docs/compatibility.md) is the entry point
for the current support contract. CPU and Metal `f32` statevector execution are
formal surfaces; CPU `f64` and explicit CUDA `f32` statevector execution are
experimental. Backend selection is explicit and does not silently fall back to a
different device. The matrix links to user-facing reference material.
The QURI extra requires core/circuit/rust `>=0.28.0` (locked to `0.28.0`).

Useful entry points:

- [API reference generation and viewing](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md)
- [Python API reference](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md)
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
