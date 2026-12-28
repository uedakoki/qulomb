#!/usr/bin/env bash
set -euo pipefail
[[ "$(uname -sm)" == "Linux x86_64" ]] \
    || { echo "Kani not run: x86_64 Linux required" >&2; exit 1; }
# Use the installed driver: the proxies can auto-install even on --version.
export CARGO_NET_OFFLINE=true RUSTUP_AUTO_INSTALL=0
version=$(kani-driver --version) && [[ "$version" == "Kani Rust Verifier 0.68.0 (standalone)"* ]] \
    || { echo "Kani not run: preinstalled kani-driver 0.68.0 required" >&2; exit 1; }
kani-driver kani -p qulomb-core --lib -Z stubbing
kani-driver verification/pair-index/rust_pair.rs
