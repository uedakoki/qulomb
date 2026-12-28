#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 2 || ( $1 != setup && $1 != run ) || $(uname -sm) != "Linux x86_64" ]]; then
    echo "Usage on Linux x86_64: bash verification/kani_env.sh setup|run DIRECTORY" >&2
    exit 2
fi
if [[ $1 == setup ]]; then
    mkdir -p -- "$(dirname -- "$2")"
    mkdir -- "$2"
else
    export CARGO_NET_OFFLINE=true RUSTUP_AUTO_INSTALL=0
    if [[ ! -d $2 ]]; then
        echo "Missing Kani environment. Run just setup-kani first." >&2
        exit 1
    fi
fi
base=$(cd -- "$2" && pwd -P)
host=x86_64-unknown-linux-gnu
nightly=nightly-2026-08-21-$host
kani="$base/kani-0.68.0"
export CARGO_HOME="$base/cargo" RUSTUP_HOME="$base/rustup" RUSTUP_TOOLCHAIN="$nightly"
toolchain="$RUSTUP_HOME/toolchains/$nightly"
export CARGO_TARGET_DIR="$base/build"
unset RUSTC RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER

if [[ $1 == setup ]]; then
    url=https://github.com/model-checking/kani/releases/download/kani-0.68.0
    curl --fail --location --silent --show-error "$url/kani-0.68.0-$host.tar.gz" -o "$base/kani.tar.gz"
    (
        cd "$base"
        echo "32e2b484d73ede0bbf64a2cf0879c4259422497d8aec4ee67d448de9ae7843d3  kani.tar.gz" | sha256sum -c -
        tar -xzf kani.tar.gz
    )
    [[ $(cat "$kani/rust-toolchain-version") == "$nightly" ]]
    rustup toolchain install "$nightly" --profile minimal --no-self-update \
        --component rustc-dev,llvm-tools-preview,rust-src
    ln -s "$toolchain" "$kani/toolchain"
    "$toolchain/bin/cargo" fetch --locked --target "$host"
    (
        cd "$CARGO_HOME"
        archive=registry/cache/index.crates.io-1949cf8c6b5b557f/backtrace-0.3.76.crate
        echo "bb531853791a215d7c62a30daf0dde835f381ab5de4589cfe7c649d2cbe92bd6  $archive" | sha256sum -c -
        tar -xzf "$archive"
        # Kani's standard library and the prelude both export this macro.
        source=backtrace-0.3.76/src/types.rs
        [[ $(grep -cFx '        unreachable!()' "$source") == 1 ]]
        sed -i 's/^        unreachable!()$/        std::unreachable!()/' "$source"
        echo 'paths = ["cargo/backtrace-0.3.76"]' > config.toml
    )
fi

if [[ ! -x "$toolchain/bin/rustc" || ! -x "$toolchain/bin/cargo" ||
      ! -x "$kani/bin/kani-driver" || ! -f "$CARGO_HOME/config.toml" ]]; then
    echo "Incomplete Kani environment. Run just setup-kani with a new directory." >&2
    exit 1
fi
export PATH="$kani/bin:$toolchain/bin:$PATH"
[[ $(rustc --version) == "$(cat "$kani/rustc-version")" ]]
active=$(cargo tree --offline --locked -p qulomb-core -i backtrace --depth 0)
[[ "$active" == "backtrace v0.3.76 ($CARGO_HOME/backtrace-0.3.76)" ]] || {
    echo "Expected the isolated backtrace dependency" >&2
    exit 1
}
if [[ $1 == run ]]; then
    exec bash verification/check_kani.sh
fi
"$kani/bin/kani-driver" --version
