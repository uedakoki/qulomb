#!/usr/bin/env bash
set -euo pipefail
umask 077

[[ $# == 1 ]] || { echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ $(uname -sm) == "Linux x86_64" ]]
[[ $(charon version) == *f981ec142c425fd41aa6b1087112af0cb55c9409* ]]
[[ $(charon toolchain-version) == 'nightly-2026-11-25' ]]
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib build}"
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
export CARGO_NET_OFFLINE=true RUSTUP_AUTO_INSTALL=0 CARGO_BUILD_JOBS=1
export CARGO_TARGET_DIR="$out/cargo" TMPDIR="$out/tmp"
mkdir -- "$TMPDIR"
export PYTHONPATH="$root/verification/noise-source:$root/verification/pair-index"
plan="$root/verification/heterogeneous-plan-source"
python3 -B "$plan/lower.py" "$root" > "$out/NativePlan.lean"
python3 -B "$plan/cpu_raw_source.py" "$out/stock"
# Also check the raw result publication, including wrapper and first error bridge.
python3 -B "$root/verification/pair-index/extract_host_state_numbers.py" > "$out/HostSource.lean"
bash "$here/verify-admission.sh" "$out/admission" | tee "$out/admission.log"
(
    cd -- "$root/crates/qulomb-core"
    RUST_LOG=error charon cargo --preset=aeneas --sysroot=default \
        --start-from 'crate::simulator::cpu::kernels::apply_two_qubit_matrix_f32' \
        --start-from 'crate::simulator::cpu::kernels::apply_two_qubit_matrix_f64' \
        --dest-file "$out/Dense.llbc" --print-llbc -- \
        --locked --offline --lib --no-default-features > "$out/Dense.llbc.txt" 2> "$out/charon.log"
)
python3 -B "$here/lower_cpu_dense.py" "$root" "$out/Dense.llbc.txt" > "$out/NativeCpuDense.lean"
cp "$out/stock/CpuRaw.lean" "$here"/{UnitaryAdmission,CpuDenseRoundoff}.lean "$out/"
export LEAN_PATH="$out:$out/admission:$out/admission/ordered-unitary:$LEAN_PATH"
(
    cd -- "$out"
    for module in NativeCpuDense UnitaryAdmission CpuRaw CpuDenseRoundoff; do
        lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
        allowed='propext|Classical\.choice|Quot\.sound'
        while IFS= read -r used; do
            [[ "$used" =~ ^($allowed)(,\ ($allowed))*$ ]]
        done < <(sed -n 's/^.* depends on axioms: \[\(.*\)\]$/\1/p' "$module.log")
    done
)
bash "$here/check-public-dense.sh" "$out/public" "$out"
