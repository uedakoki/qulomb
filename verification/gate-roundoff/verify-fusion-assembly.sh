#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# == 3 ]] || { echo "usage: $0 NEW_OUTPUT CPU_DENSE_PROOF_OUTPUT CPU_PAIR_PROOF_OUTPUT" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
dense=$(cd -- "$2" && pwd)
pair=$(cd -- "$3" && pwd)
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib/Aeneas build}"
cmp "$dense/CpuDenseRoundoff.lean" "$root/verification/gpu-unitary-source/CpuDenseRoundoff.lean"
pair_source="$root/verification/pair-index/cpu-pair-source"
# The authenticated generated Lean, not arbitrary prior binaries.
(cd -- "$pair"; sha256sum --check "$here/fusion-pair-artifacts.sha256")
for unit in AssemblyOrder GroupOrder Action Step FloatBits; do
    cmp "$pair/Pair/$unit.lean" "$pair_source/$unit.lean"
done
cmp "$pair/Pair/Fusion.lean" "$root/verification/pair-index/Fusion.lean"
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
sha256sum "$pair/Pair.llbc" "$pair/Pair/Funs.lean" "$pair/Pair/Types.lean" "$dense/CpuDenseRoundoff.lean" > "$out/inputs.sha256"
export PYTHONPATH="$root/verification/noise-source"
export LEAN_PATH="$out:$dense:$dense/admission:$dense/admission/ordered-unitary:$LEAN_PATH"
python3 -B "$here/lower_fusion_assembly.py" "$root" > "$out/NativeFusionAssembly.lean"
cp "$here/"{GateRoundoff,FusionAssembly}.lean "$out/"
mkdir "$out/Pair"
cp "$pair/Pair/"{Funs,Types}.lean "$out/Pair/"
cp "$pair_source/"{FloatBits,GroupOrder,AssemblyOrder}.lean "$out/Pair/"
cp "$root/verification/pair-index/Fusion.lean" "$out/Pair/"
(
    cd -- "$out"
    for unit in FloatBits Types Funs Fusion GroupOrder AssemblyOrder; do
        lean -DwarningAsError=true -o "Pair/$unit.olean" "Pair/$unit.lean"
    done
    lean -DwarningAsError=true -o GateRoundoff.olean GateRoundoff.lean | tee reuse.log
    lean -DwarningAsError=true -o NativeFusionAssembly.olean NativeFusionAssembly.lean
    lean -DwarningAsError=true -o FusionAssembly.olean FusionAssembly.lean | tee lean.log
    lean -DwarningAsError=true "$here/FusionAssemblyCaller.lean" | tee caller.log
)
if grep -q 'sorryAx' "$out/lean.log" "$out/reuse.log" "$out/caller.log"; then exit 1; fi
