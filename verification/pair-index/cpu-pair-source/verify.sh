#!/usr/bin/env bash
set -euo pipefail

proof=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$proof/../../.." && pwd)
out=$(realpath -- "${1:?Supply a directory for generated code and proof logs}")
mkdir -p "$out/Pair"
: "${LEAN_PATH:?Set LEAN_PATH to the compiled Lean backend for the pinned Aeneas version}"
export CARGO_NET_OFFLINE=true RUSTUP_AUTO_INSTALL=0
export TMPDIR="$out/tmp" CARGO_TARGET_DIR="$out/cargo"
mkdir -p "$TMPDIR"
export CARGO_BUILD_JOBS=1 LEAN_NUM_THREADS=1

charon_version=$(charon version)
aeneas_version=$(aeneas -version)
lean_version=$(lean --version)
printf '%s\n' "$charon_version" "$aeneas_version" "$lean_version"
[[ "$charon_version" == *f981ec1* && "$aeneas_version" == *b89ab1e* && "$lean_version" == "Lean (version 4.36.0,"* ]] \
    || { echo "Pinned Charon, Aeneas and Lean versions are required." >&2; exit 1; }
[[ "$(charon toolchain-version)" == nightly-2026-11-25* ]] \
    || { echo "Pinned Charon Rust nightly 2026-11-25 is required." >&2; exit 1; }

(
    cd "$root/crates/qulomb-core"
    charon cargo --preset=aeneas --sysroot=default \
        --start-from 'crate::simulator::cpu::kernels::pair::*' \
        --start-from 'crate::simulator::cpu::kernels::pauli::for_each_rotation_pair' \
        --start-from 'crate::statevector::StateVector::parts' \
        --start-from 'crate::statevector::StateVector::parts_mut' \
        --start-from 'crate::simulator::cpu::execution::cpu_plan_backend' \
        --start-from 'crate::simulator::fusion::planner::order::*' \
        --start-from 'crate::simulator::fusion::assembly::order::*' --dest-file "$out/Pair.llbc" \
        -- --locked --offline --lib --no-default-features
)
aeneas -warnings-as-errors -backend lean "$out/Pair.llbc" -dest "$out/Pair" -split-files -namespace QulombPair
# The pinned backend names Rust float types without providing their Lean carriers.
# Preserve the raw output and only supply the names via an import; no body is edited.
mv "$out/Pair/Types.lean" "$out/Pair/Types.aeneas.lean"
awk '{ print } /^public import Aeneas$/ { print "public import Pair.FloatBits"; added++ }
     END { if (added != 1) exit 1 }' "$out/Pair/Types.aeneas.lean" > "$out/Pair/Types.lean"
cp "$proof"/{FloatBits,Step,Compose,Traversal,Action,Basis,StateBuffers,PauliAction,PauliNumerics,GroupOrder,PlanOrder,PlanTrace,AssemblyOrder}.lean "$out/Pair/"
cp "$proof/../PairIndex.lean" "$out/Pair/Coordinatization.lean"
cp "$proof/../Fusion.lean" "$out/Pair/Fusion.lean"
cp "$proof/../ScalarAngle.lean" "$out/Pair/ScalarAngle.lean"
export LEAN_PATH="$out:$LEAN_PATH"
(
    cd "$out"
    for f in FloatBits Types Funs Coordinatization Step Compose Traversal Action \
        Fusion Basis StateBuffers ScalarAngle PauliAction PauliNumerics GroupOrder PlanOrder PlanTrace AssemblyOrder; do
        lean -j 1 -s 32768 -DwarningAsError=true -o "Pair/$f.olean" "Pair/$f.lean"
    done
)

printf "CPU pair and fusion source proofs passed.\n"
