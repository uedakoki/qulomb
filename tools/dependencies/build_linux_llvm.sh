#!/usr/bin/env bash
# The upstream binary requires glibc 2.34. Build the same LLVM for the wheel's ABI.
set -euo pipefail

output=${1:?Usage: build_linux_llvm.sh OUTPUT}
mkdir -p "$output"
output=$(realpath "$output")
image=quay.io/pypa/manylinux_2_28_x86_64@sha256:39df0042d5cc900b085aa25a0659368b42a0006c54c474299b785b44c1b4ff82
jobs=${QULOMB_LLVM_JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]?$ ]] || exit 2

docker --context "${QULOMB_DOCKER_CONTEXT:-default}" run --rm -i --platform linux/amd64 \
    --user "$(id -u):$(id -g)" --cpus "$jobs" --memory "$((jobs + 6))g" \
    --pids-limit 512 --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$output,dst=/llvm" --workdir /llvm "$image" \
    /usr/bin/env -i HOME=/llvm/home \
    PATH=/llvm/tools/bin:/opt/rh/gcc-toolset-14/root/usr/bin:/usr/local/bin:/usr/bin:/bin \
    /bin/bash -euo pipefail -s -- "$jobs" <<'BUILD'
jobs=$1
python=/opt/python/cp313-cp313/bin/python
project=llvm-project-23.1.0.src
if [[ ! -f $project.tar.xz ]]; then
    curl --fail --location --retry 2 --output "$project.tar.xz" \
        "https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.0/$project.tar.xz"
fi
echo "ab1f0e3ec52448c33e8782eaf0422504b87c7b016b22514653ee0d8fcee479ff  $project.tar.xz" | sha256sum --check
mkdir -p "$HOME"
"$python" -m venv tools
echo "ninja==1.13.0 --hash=sha256:fb46acf6b93b8dd0322adc3a4945452a4e774b75b91293bafcc7b7f8e6517dfa" \
    | tools/bin/python -m pip install --require-hashes --only-binary=:all: -r /dev/stdin
tar -xJf "$project.tar.xz" "$project/llvm" "$project/cmake" "$project/third-party" "$project/libc"
cmake -S "$project/llvm" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$python" -DCMAKE_INSTALL_PREFIX=/llvm/install \
    -DBUILD_SHARED_LIBS=OFF -DLLVM_TARGETS_TO_BUILD='X86;NVPTX' \
    -DLLVM_ENABLE_DUMP=ON -DLLVM_ENABLE_RTTI=ON -DLLVM_ENABLE_LIBEDIT=OFF \
    -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DLLVM_BUILD_TOOLS=OFF -DLLVM_INCLUDE_TOOLS=ON -DLLVM_ENABLE_WARNINGS=OFF \
    -DLLVM_PARALLEL_LINK_JOBS=1
ninja -C build -j "$jobs" llvm-config install
install -m 755 build/bin/llvm-config install/bin/llvm-config
test "$(install/bin/llvm-config --version)" = 23.1.0
test "$(install/bin/llvm-config --targets-built)" = 'X86 NVPTX'
install/bin/llvm-config --link-static --libs --system-libs
touch install/.tracel-llvm-installed
BUILD
