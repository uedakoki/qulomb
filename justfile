set positional-arguments

default:
    @just --list

# Rebuild the native extension after editing Rust sources.
rebuild:
    uv sync --locked --all-groups --extra quri --reinstall-package qulomb

agent-preflight:
    @set -eu; git status --short --branch; git remote -v; just metal-doctor

fmt-python:
    uv run --locked ruff format .

fmt-rust:
    cargo fmt --all

fmt: fmt-python fmt-rust

fmt-check-python:
    uv run --locked ruff format --check .

fmt-check-rust:
    cargo fmt --all -- --check

fmt-check: fmt-check-python fmt-check-rust

lint-python:
    uv run --locked ruff check .

lint-rust:
    cargo clippy --locked --workspace --all-targets --all-features -- -D warnings -W clippy::unwrap_used -W clippy::expect_used -W clippy::undocumented_unsafe_blocks -W clippy::doc_markdown -W clippy::missing_errors_doc -W clippy::missing_panics_doc -W clippy::must_use_candidate

lint: lint-python lint-rust

typecheck:
    uv run --locked --extra quri ty check python

test-python:
    QULOMB_FORCE_METAL_UNAVAILABLE=1 uv run --locked --group test --extra quri pytest tests -q

test-rust:
    cargo test --locked --workspace

check-rust-features:
    cargo check --locked --workspace --all-targets --all-features

cargo-tree-features:
    cargo fetch --locked
    cargo tree --locked --offline -e features -p qulomb-core -p qulomb-python

test: test-python test-rust

generate-gate-compatibility:
    uv run --locked python scripts/generate_gate_compatibility.py

check-gate-compatibility:
    uv run --locked python scripts/generate_gate_compatibility.py --check

check-docs:
    uv run --locked python scripts/ci/check_docs.py

build-api-docs:
    uv run --locked --group docs --extra quri python -W error::UserWarning -m pdoc --docformat google --no-show-source -o build/api qulomb qulomb_quri '!^qulomb\.' '!^qulomb_quri\.'

build-user-site output requirements="docs/site/requirements.txt":
    uv run --locked --isolated --extra quri --python 3.13 \
      --with-requirements {{quote(requirements)}} \
      python -m scripts.ci.build_user_site {{quote(output)}}

test-metal:
    uv run --locked --no-sync python -m tools.diagnostics test-metal

metal-doctor:
    uv run --locked --group test python -m qulomb._metal_diagnostics

cuda-doctor:
    python3 -m tools.diagnostics cuda-doctor

test-cuda-runtime:
    python3 -m tools.diagnostics test-cuda-runtime

cuda-probe *args:
    if [ "${1-}" = "--" ]; then shift; fi; python3 -m tools.diagnostics cuda-probe "$@"

cuda-parity-evidence:
    python3 -m tools.diagnostics cuda-parity-evidence

cuda-error-probe *args:
    if [ "${1-}" = "--" ]; then shift; fi; python3 -m tools.diagnostics cuda-error-probe "$@"

cuda-python-smoke:
    python3 -m tools.diagnostics cuda-python-smoke

cuda-host-evidence:
    python3 -m tools.diagnostics cuda-host-evidence

wheel-smoke:
    uv run --locked python -m tools.dependencies.wheel_smoke

# Official digest-pinned manylinux build; do not enter the host Nix toolchain.
build-linux-wheel python output:
    bash tools/dependencies/build_linux_wheel.sh "{{ python }}" "{{ output }}"

# Build for the current Apple Silicon macOS only; older OS support needs its own validation.
# Keep symbols: Nix Rust 1.94 stripping corrupts Mach-O string pools with Apple linker 27.
build-metal-wheel python output="dist":
    uv run --no-project --python "{{ python }}" --with maturin==1.16.0 "{{ python }}" -m tools.dependencies.wheel_build --python "{{ python }}" --output "{{ output }}"

dependency-audit:
    uv lock --check
    cargo metadata --locked --no-deps --format-version 1 >/dev/null
    uv run --locked --group test --extra quri pytest tests/python/test_optional_dependencies.py -q

dependency-matrix *args:
    @set -eu; \
        if [ "$#" -eq 1 ] && [ "$1" = "--forward" ]; then set -- --forward-python python3.14; fi; \
        uv run --locked python -m tools.dependencies.matrix "$@"

test-msrv check="msrv":
    python3 tools/dependencies/rust_check.py {{ check }}

audit-dependencies ecosystem="all":
    python3 -m tools.dependencies.audit --ecosystem {{ ecosystem }}

lint-workflows:
    python3 -m tools.dependencies.lint_workflows

check-python: fmt-check-python lint-python typecheck check-gate-compatibility dependency-audit test-python wheel-smoke build-api-docs

check-rust: fmt-check-rust lint-rust check-rust-features test-rust

check: check-python check-rust check-docs

import 'verification/formal.just'

verify-specs:
    bash verification/check_lean.sh
