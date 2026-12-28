#!/usr/bin/env bash
# tracel's prebuilt macOS LLVM links to the builder's Homebrew zstd.
set -euo pipefail
test "$(uname -s)/$(uname -m)" = Darwin/arm64
output=${QULOMB_LLVM_BUILD:-target/metal-wheel-llvm}
jobs=${QULOMB_LLVM_JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]?$ ]] || exit 2
mkdir -p "$output"
cd "$output"
project=llvm-project-23.1.0.src
prefix="$PWD/wheel-home/Library/Application Support/tracel/tracel-llvm-23.1.0-4"
config="$prefix/bin/llvm-config"
stamp="$prefix/.tracel-llvm-installed"

if [[ ! -f $stamp ]]; then
    if [[ ! -f $project.tar.xz ]]; then
        curl --fail --location --retry 2 --output "$project.tar.xz.part" \
            "https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.0/$project.tar.xz"
        mv "$project.tar.xz.part" "$project.tar.xz"
    fi
    echo "ab1f0e3ec52448c33e8782eaf0422504b87c7b016b22514653ee0d8fcee479ff  $project.tar.xz" | /usr/bin/shasum -a 256 -c -
    /usr/bin/tar -xJf "$project.tar.xz" "$project/llvm" "$project/cmake" "$project/third-party" "$project/libc"

    cmake=$(command -v cmake)
    python=$(command -v python3)
    sdk=$(env -u SDKROOT -u DEVELOPER_DIR /usr/bin/xcrun --show-sdk-path)
    apple=(env -i HOME="$HOME" PATH=/usr/bin:/bin:/usr/sbin:/sbin SDKROOT="$sdk")
    "${apple[@]}" "$cmake" -S "$project/llvm" -B build -G "Unix Makefiles" \
        -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
        -DCMAKE_C_FLAGS="-ffile-prefix-map=\"$PWD\"=/qulomb/llvm" \
        -DCMAKE_CXX_FLAGS="-ffile-prefix-map=\"$PWD\"=/qulomb/llvm" \
        -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$python" -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DBUILD_SHARED_LIBS=OFF -DLLVM_TARGETS_TO_BUILD=AArch64 \
        -DLLVM_ENABLE_DUMP=ON -DLLVM_ENABLE_RTTI=ON -DLLVM_ENABLE_LIBEDIT=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
        -DLLVM_BUILD_TOOLS=OFF -DLLVM_INCLUDE_TOOLS=ON -DLLVM_ENABLE_WARNINGS=OFF
    "${apple[@]}" "$cmake" --build build --parallel "$jobs" --target llvm-config install
    mkdir -p "$prefix/bin"
    install -m 755 build/bin/llvm-config "$config"
fi

test "$("$config" --version)" = 23.1.0
test "$("$config" --targets-built)" = AArch64
test -f "$prefix/lib/libLLVMAArch64CodeGen.a"
grep -Ex 'LLVM_ENABLE_ZSTD:[A-Z]+=OFF' build/CMakeCache.txt
libs=$("$config" --link-static --system-libs)
echo "LLVM static system libraries: $libs"
[[ $libs != *zstd* ]]
[[ -f $stamp ]] || touch "$stamp"
