#!/usr/bin/env bash
set -euo pipefail

minor=${1:?Usage: build_linux_wheel.sh 3.12|3.13 OUTPUT}
case "$minor" in
    3.12) abi=cp312-cp312 ;;
    3.13) abi=cp313-cp313 ;;
    *) echo 'Only ordinary CPython 3.12 and 3.13 are supported' >&2; exit 2 ;;
esac
output=${2:?An output directory is required}
mkdir -p "$output"
output=$(realpath "$output")
source_root=$(cd "$(dirname "$0")/../.." && pwd)
if [[ -e "$source_root/.git" ]]; then
    source_epoch=$(git -C "$source_root" log -1 --format=%ct)
else
    source_epoch=$(stat -c %Y "$source_root/Cargo.lock")
fi
image=quay.io/pypa/manylinux_2_28_x86_64@sha256:39df0042d5cc900b085aa25a0659368b42a0006c54c474299b785b44c1b4ff82
llvm=${QULOMB_LLVM_BUILD:-"$output/llvm"}
bash "$source_root/tools/dependencies/build_linux_llvm.sh" "$llvm"
llvm=$(realpath "$llvm/install")
bundle=/opt/llvm/tracel/tracel-llvm-23.1.0-4

docker --context "${QULOMB_DOCKER_CONTEXT:-default}" run --rm -i --platform linux/amd64 \
    --user "$(id -u):$(id -g)" \
    --cpus 4 --memory 10g --pids-limit 512 --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$source_root,dst=/src,readonly" \
    --mount "type=bind,src=$llvm,dst=$bundle,readonly" \
    --mount "type=bind,src=$output,dst=/io" --workdir /src "$image" \
    /usr/bin/env -i HOME=/io/home CARGO_HOME=/io/cargo CARGO_TARGET_DIR=/io/target \
    SOURCE_DATE_EPOCH="$source_epoch" \
    QULOMB_BUILD_IMAGE="$image" CARGO_BUILD_JOBS=4 CC=/opt/rh/gcc-toolset-14/root/usr/bin/gcc \
    CXX=/opt/rh/gcc-toolset-14/root/usr/bin/g++ \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=/opt/rh/gcc-toolset-14/root/usr/bin/gcc \
    XDG_DATA_HOME=/opt/llvm \
    PATH="/io/toolchain/bin:$bundle/bin:/opt/rh/gcc-toolset-14/root/usr/bin:/usr/local/bin:/usr/bin:/bin" \
    /bin/bash -euo pipefail -s -- "$abi" <<'BUILD'
abi=$1
python=/opt/python/$abi/bin/python
test "$(llvm-config --version)" = 23.1.0
test -f "$(llvm-config --libdir)/libLLVMX86CodeGen.a"
test -f "$(llvm-config --libdir)/libLLVMNVPTXCodeGen.a"
mkdir -p /io/home
if [ ! -x /io/toolchain/bin/rustc ]; then
    bootstrap=$(mktemp -d)
    cd "$bootstrap"
    archive=rust-1.99.1-x86_64-unknown-linux-gnu.tar.xz
    curl --fail --location --retry 2 --output "$archive" "https://static.rust-lang.org/dist/$archive"
    echo "231fcae47ee950621374725b5fc3b5441d2fbda2955ac45dd7dc816d8876cfe7  $archive" | sha256sum --check
    tar -xJf "$archive"
    ./rust-1.99.1-x86_64-unknown-linux-gnu/install.sh --prefix=/io/toolchain \
        --components=rustc,cargo,rust-std-x86_64-unknown-linux-gnu --disable-ldconfig
    cd /src
    rm -rf -- "$bootstrap"
fi
rustc --version
cargo --version
gcc --version
test "$(rustc --version | cut -d' ' -f2)" = 1.99.1
if [ ! -x /io/tools/bin/maturin ]; then
    "$python" -m venv /io/tools
    /io/tools/bin/python -m pip install --only-binary=:all: maturin==1.16.0
fi
test "$(/io/tools/bin/maturin --version)" = 'maturin 1.16.0'
cd /src
"$python" --version
"$python" - <<'PYTHON'
import json, os, pathlib, subprocess, sys
record = {name: subprocess.check_output(command, text=True).strip() for name, command in {
    "rust": ["rustc", "--version"], "cargo": ["cargo", "--version"],
    "compiler": ["gcc", "--version"], "llvm": ["llvm-config", "--version"]
}.items()}
record["image"] = os.environ["QULOMB_BUILD_IMAGE"]
record["python"] = sys.version
record["maturin"] = subprocess.check_output(["/io/tools/bin/maturin", "--version"], text=True).strip()
pathlib.Path("/io/toolchain.json").write_text(json.dumps(record, sort_keys=True) + "\n")
PYTHON
export PATH="/io/tools/bin:$PATH"
"$python" -m tools.dependencies.wheel_build --linux --python "$python" --output /io
BUILD
