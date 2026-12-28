#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo "usage: $0 NEW_OUTPUT CPU_DENSE_PROOF_OUTPUT|--gpu-source" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib/Aeneas build}"
if [[ "$2" == --gpu-source ]]; then
    mkdir -- "$1"
    out=$(cd -- "$1" && pwd)
    git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
    export PYTHONPATH="$root/verification/noise-source"
    export LEAN_PATH="$out:$LEAN_PATH"
    python3 -B "$here/lower_rotation_stage.py" "$root" "$out"
    python3 -B "$here/lower_named_gpu.py" "$root" "$out"
    cp "$here/"{GateRoundoff,NamedAngleEgress,GpuNamedAngleBoundary}.lean "$out/"
    cp "$root/verification/pair-index/ScalarAngle.lean" "$out/"
    cp "$root/verification/heterogeneous-plan-source/"{CircuitOrderSpec,PlanModel}.lean "$out/"
    python3 -B "$root/verification/gpu-diagonal-source/lower.py" "$root" > "$out/NativeDiagonal.lean"
    cp "$root/verification/gpu-diagonal-source/DiagonalProof.lean" "$out/"
    cp "$root/verification/gpu-permutation-source/Permutation.lean" "$out/"
    (
        cd -- "$out"
        for mod in NativeRotationStage ScalarAngle GateRoundoff NamedAngleEgress PlanModel \
            NativeDiagonal DiagonalProof Permutation ActualGpuNamedAngle CircuitOrderSpec; do
            lean -DwarningAsError=true -o "$mod.olean" "$mod.lean" > "$mod.log"
        done
        lean -DwarningAsError=true GpuNamedAngleBoundary.lean | tee gpu-named-angle.log
    )
    exit
fi
dense=$(cd -- "$2" && pwd)
cmp "$dense/CpuDenseRoundoff.lean" "$root/verification/gpu-unitary-source/CpuDenseRoundoff.lean"
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
rustc --version > "$out/rust-version.txt"
export PYTHONPATH="$root/verification/noise-source"
export LEAN_PATH="$out:$dense:$dense/admission:$dense/admission/ordered-unitary:$LEAN_PATH"
python3 -B "$here/lower_rotation_stage.py" "$root" "$out"
cp "$here/"{RotationStage,GateRoundoff,NamedAngleEgress}.lean "$out/"
cp "$root/verification/pair-index/ScalarAngle.lean" "$out/"
(
    cd -- "$out"
    lean -DwarningAsError=true -o NativeRotationStage.olean NativeRotationStage.lean
    lean -DwarningAsError=true RotationStage.lean | tee lean.log
    for module in ScalarAngle GateRoundoff; do
        lean -DwarningAsError=true -o "$module.olean" "$module.lean" > "$module.log"
    done
    lean -DwarningAsError=true NamedAngleEgress.lean | tee named-angle-egress.log
    allowed='propext|Classical\.choice|Quot\.sound'
    while IFS= read -r used; do
        [[ "$used" =~ ^($allowed)(,\ ($allowed))*$ ]]
    done < <(sed -n 's/^.* depends on axioms: \[\(.*\)\]$/\1/p' lean.log named-angle-egress.log)
    rustc --edition 2024 -Dwarnings -O half.rs -o half
    ./half | tee actual-half.log
)
