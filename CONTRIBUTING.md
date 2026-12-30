# Contributing

English | [日本語](CONTRIBUTING.ja.md)

Qulomb is pre-alpha; specifications and public APIs may change. Small bug fixes,
tests, documentation improvements, and clearly scoped features are welcome.

## Prerequisites

For CPU source development, install Git, [rustup](https://rustup.rs/),
[uv](https://docs.astral.sh/uv/getting-started/installation/) (>=0.11.14), and
[just](https://github.com/casey/just#installation) (>=1.51.0). A native C compiler
and linker are also required: for example GCC and the platform development
headers on Linux, or Xcode Command Line Tools on macOS. CPU builds do not require
CUDA, Vulkan, or a GPU SDK.

`rust-toolchain.toml` selects Rust 1.99.1 with rustfmt and Clippy for daily
checks. The CPU minimum supported Rust version is **1.95**, checked
separately with `just test-msrv`; the development pin does not raise the MSRV.
`.python-version` selects ordinary CPython 3.13. uv can download it without a
`python3.13` command on PATH. To use another compatible interpreter, set
`UV_PYTHON` to its version or executable path. The [wheel targets](docs/distribution.md)
use standard CPython 3.12 and 3.13.

## Setup and build

From a checkout, without entering a Nix shell:

```bash
git clone https://github.com/uedakoki/qulomb.git
cd qulomb
rustup toolchain install 1.99.1 --profile minimal --component rustfmt --component clippy
uv python install 3.13
uv sync --locked --all-groups --extra quri
uv run --locked --extra quri python examples/bell_state.py
```

This creates `.venv`, builds the native extension, and installs the locked test,
API documentation, and development tools. The `dev` group provides Ruff
0.17.6, ty 0.0.115, and maturin 1.16.0, also making them available to subprocesses
such as the schema generator and wheel smoke checks. The isolated PEP 517
backend is independently constrained to maturin 1.16.0 in `pyproject.toml`;
`tool.maturin.locked` requires the tracked `Cargo.lock`. `uv --locked` separately
requires the tracked `uv.lock`. Build and check commands must not update either
lock implicitly. Other build frontends must provide the same maturin constraint.

Python edits are visible through the editable installation. After editing Rust
sources, rebuild the extension before running Python tests or examples:

```bash
just rebuild
```

Use the same interpreter and target directory for subsequent commands.
`CARGO_TARGET_DIR` can select a separate Cargo cache; the ordinary CPU default is
Cargo's `target/`. A host source build is not a portable distribution wheel;
[wheel distribution validation](docs/distribution.md) has separate requirements.

### Optional Nix environment

The pinned Nix environment remains supported:

```bash
nix develop
uv sync --locked --all-groups --extra quri
just check
```

The shell provides native tools and keeps its `target/nix` cache.
Rust is selected from the same `rust-toolchain.toml` through the pinned rust-overlay.
On macOS, Cargo in the Nix shell supplies `zstd` to the CubeCL LLVM build tools.
It disables the inherited `RUSTC_WRAPPER` so dependency build scripts receive the
library search path.
Both setup paths use the same named `just` commands and project lock. Tool updates should
keep the development pins and Nix environment aligned.

### Build storage in worktrees

The default Cargo `dev` profile, also inherited by `test`, disables incremental
compilation and keeps only line-table debug information. This reduces generated
data while retaining filenames and line numbers in backtraces. Rebuilding edited
Rust code can take longer, and variable inspection in a debugger requires full
debug information. Release and benchmark profiles are unchanged.

To enable full debug information and incremental compilation for one session:

```bash
CARGO_PROFILE_DEV_DEBUG=2 CARGO_PROFILE_DEV_INCREMENTAL=true just test-rust
# In a Nix shell, use the same variables before nix develop --command just test-rust.
```

Keep `target` directories and `.venv` separate for concurrently used worktrees;
uv's standard dependency cache can remain shared. Use one usual toolchain and
target directory within a worktree to avoid accumulating equivalent builds in
both `target/` and `target/nix/`. Separate MSRV and portable-wheel build directories
still serve their existing isolation requirements.

These defaults do not impose a disk quota or delete existing generated files.
When a worktree is no longer needed, preserve changes and required wheel or
research artifacts before removing it together with its generated data. Git's
clean status does not inventory ignored files.

## Preview the user site

Run these commands at the repository root and open `http://127.0.0.1:8000/qulomb/`.

```bash
preview="$(mktemp -d)"
just build-user-site "$preview/qulomb"
python3 -m http.server --bind 127.0.0.1 --directory "$preview" 8000
```

Use the build environment and CPython 3.13. Choose an output directory that does not
exist yet. uv installs the [documentation dependencies](docs/site/requirements.txt)
in a temporary environment. Update the [Japanese sources](docs/site/ja/index.md)
and [English translations](docs/site/en/index.md) together, preserving matching
section IDs. The build reads the API from this checkout and figures from
`docs/site/figures/`. The CSV `build` column identifies the build used for each
measurement. It does not indicate a package release.

## Tests and checks

```bash
just fmt           # apply Python and Rust formatting
just fmt-check     # verify formatting
just lint          # Ruff and Clippy
just typecheck     # public Python types
just test          # CPU-safe Python and Rust tests
just check-docs    # local links and document contracts
just build-api-docs
just check         # complete ordinary quality gate, including wheel smoke and docs
```

Run the focused tests nearest a change, then `just check` before requesting
review. Documentation-only changes can use `git diff --check` and
`just check-docs`. Keep generated HTML under ignored `build/api/` local.

Optional fast Git hooks use the same tools without requiring Nix:

```bash
uv tool run pre-commit install
uv tool run pre-commit run --all-files
```

Additional opt-in gates (`just test-msrv`, `just dependency-matrix`,
`just audit-dependencies`, and `just lint-workflows`) have their own tools,
including cargo-deny, pip-audit, actionlint, and shellcheck. They are not
prerequisites for the CPU source build or part of every `just check`.

The wheel declares `numpy<2.6` only for the `quri` extra. When testing the minimum
and latest QURI Parts versions, `just dependency-matrix` relies on the wheel for
this constraint. The `current` check uses `uv.lock`. Standalone Qulomb has no such
upper bound.

Until 15:00 UTC on January 1, 2027, the `quality` and `release-candidate`
workflows for 0.1.0a5 continue with a warning if the only finding in the QURI
profile is [CVE-2026-137940](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
in Pillow 13.0.0. Qulomb and its examples do not call the affected `ImageMath`
operations directly. Release candidates that lock this version of Pillow expire
at the same time. The default `just audit-dependencies` command and periodic
audits still fail on this finding.

## Optional Metal checks

The GitHub Actions `quality` workflow runs CPU tests. For Metal-related changes
and manual runs, the macOS `metal_build` job also compiles the Metal tests.
The hosted job does not use a GPU, so the summary records Metal execution as
`not-run`. When changing Metal behavior, test the same commit on hardware and
report the results in the PR. Release candidate validation runs both the Metal
suite and the 25-qubit test on a physical Mac.

Metal requires an Apple Silicon Mac and a native SDK/runtime supporting MSL 3.2. Build and verify
it explicitly, using either setup path:

```bash
just test-metal
uv run --no-sync python examples/quri_estimator_helpers.py --vqe --device metal --precision f32 --iterations 2 --measured-runs 1
```

`test-metal` rebuilds with the Metal feature, requires doctor status `available`,
then runs the Python and Rust Metal tests. It honors `UV_PYTHON` and an existing
`CARGO_TARGET_DIR`; otherwise its cache is `target/dev`. The Nix shell retains
`target/nix`. Use `uv run --no-sync` after the Metal build so an ordinary CPU sync
does not replace it. `just test` deliberately forces Metal unavailable and does
not establish GPU success. See the [Apple Silicon examples](docs/apple_silicon_workflows.md).

## Check CUDA and Vulkan on Linux

On Linux x86_64, check the [GPU requirements](docs/user_guide.md#selecting-a-backend).
Enable both features from the repository root. Run `just rebuild` to return to a CPU build.

```bash
uv sync --locked --all-groups --extra quri --reinstall-package qulomb \
  --config-setting=build-args=--features=cuda,vulkan
```

Test each GPU separately. For Vulkan, replace the example name with the exact
physical GPU `deviceName` from `vulkaninfo --summary`. Use `--no-sync` to keep the
GPU-enabled extension installed.

```bash
QULOMB_TEST_PRECISION_DEVICES=cuda uv run --no-sync pytest tests/quri/test_simulation_precision.py
export QULOMB_VULKAN_ADAPTER='NVIDIA GeForce RTX 4070 SUPER'
QULOMB_TEST_PRECISION_DEVICES=vulkan uv run --no-sync pytest tests/quri/test_simulation_precision.py
```

`test_vm` requires `quri-vm`. If it is unavailable, append `-k 'not test_vm'` to each
command and record that you skipped VM coverage.
Report CPU, CUDA and Vulkan results separately and identify any hardware checks you skipped.

## Pull requests and generated files

Describe the problem, scope, relevant tests and results, and any unavailable
platform checks. Use a conventional commit title with a gitmoji and a short
body explaining the change. Conversations, developer documentation, Issue / PR / review content, and CI
summaries are in Japanese. User-facing documentation and this contributing guide
use Japanese as the source: edit Japanese first and translate into English in
the same change. Code identifiers, comments, and in-code API documentation remain
in English. Preserve technical names and verbatim code or logs.

Find the relevant definitions and theorems in the [formal specification index](verification/README.md).
When observable behavior changes, update the formal specification, public documentation
and regression tests. The [verification instructions](verification/PUBLIC.md) describe
the scope and prerequisites. See the [user guide](docs/user_guide.md) and
[API reference](docs/api_reference.md) for usage examples.

For gate catalog changes, edit `schemas/quri_gate_compatibility.json`, then run:

```bash
just generate-gate-compatibility
just check-gate-compatibility
```

The generator writes `python/qulomb_quri/_generated_gate_compatibility.py` and the tables
in `docs/site/{ja,en}/compatibility.md`. Leave these generated sections to the generator.
It requires the locked Ruff formatter. For benchmark results, include the inputs,
commands, source revision and reason for changing the baseline.

Report ordinary bugs and security issues through
[GitHub Issues](https://github.com/uedakoki/qulomb/issues).
