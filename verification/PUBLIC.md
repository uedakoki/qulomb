# Reproduce formal checks

[日本語](PUBLIC.ja.md) · [Index of formal definitions and theorems (Japanese)](README.md)

## Check theorems with Lean

Install just, Bash, Python 3.12 or later, and Rust. Add [Lean 4.36.0](pair-index/lean-toolchain)
to `PATH`. Run this command at the repository root.

```sh
just verify-specs
```

The [Lean script](check_lean.sh) extracts expressions from selected Rust and Python
sources and checks specific definitions and theorems. Missing required declarations
and Lean warnings fail the check. For example, [`PairIndex.pair_spec`](pair-index/PairIndex.lean)
covers amplitude pair indices.

## Check the Rust implementation on Linux x86_64

Install rustup, curl, GNU tar, sha256sum, sed, and a C/C++ build environment.
Run the following command once with network access. It creates `target/kani-0.68-env`
by default and refuses to overwrite an existing directory.

```sh
just setup-kani
```

The [setup script](kani_env.sh) installs Kani 0.68.0, Rust nightly-2026-08-21,
and locked Cargo dependencies in the dedicated directory. To avoid a macro name
conflict, it verifies the SHA-256 of the `backtrace` 0.3.76 archive and qualifies
`unreachable!()` as `std::unreachable!()` in a verification-only copy.
The shared cache and distribution sources stay unchanged.

After setup, run the following command offline as often as needed to check the core
library proofs and the [Rust index calculation](pair-index/rust_pair.rs).

```sh
just verify-kani
```

Run `just verify-formal` to check Lean and then Kani. To use a different directory,
pass the same path to each command. For example, run `just setup-kani target/proofs`
followed by `just verify-formal target/proofs`.

## Limits of these checks

These commands cover only the selected proofs. Check physical GPU behavior separately.
Some other checks require historical sources or separately captured compiler output.
For example, the [Metal output check](metal-sequence/check.py) requires the original
`claim-captures/` and `claim-io.toml`. The public repository omits these records.
