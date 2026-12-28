#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 1 && ( $# != 2 || ${2-} != --terminal-probability-only && ${2-} != --mixed-only ) ]]; then
    echo "usage: $0 NEW_PROOF_OUTPUT [--terminal-probability-only|--mixed-only]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
out=$1
export PYTHONPATH="$root/verification/noise-source"
if [[ ${2-} == --terminal-probability-only ]]; then
    exec python3 -B "$here/check_terminal_probability.py" "$root" "$out"
fi
python3 -B "$here/check_trace.py" "$root" "$out" "${@:2}"
out=$(cd -- "$out" && pwd)
lean --version | tee "$out/lean-version.txt"
grep -q 'Lean (version 4.36.0,' "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
(
    cd -- "$out"
    cp "$root/verification/heterogeneous-plan-source/PlanModel.lean" .
    lean -DwarningAsError=true -o PlanModel.olean PlanModel.lean
)
for mode in baseline one-plane-only; do
    if [[ ${2-} == --mixed-only && $mode != baseline ]]; then break; fi
    path="$out/$mode"
    (
        cd -- "$path"
        LEAN_PATH="$path" lean -DwarningAsError=true -o NativeCuda.olean NativeCuda.lean
        if LEAN_PATH="$path:$out" lean -DwarningAsError=true "$here/Schedule.lean" > lean.log 2>&1; then
            test "$mode" = baseline
        elif [[ "$mode" == one-plane-only ]]; then
            grep -x 'is false' lean.log
        else
            cat lean.log
            exit 1
        fi
    )
done

unitary="$root/verification/gpu-unitary-source"
density="$root/verification/noise-source"
python3 -B "$unitary/lower_unitary.py" "$root/crates/qulomb-core/src/kernels/unitary.rs" \
    > "$out/NativeUnitary.lean"
python3 -B "$density/lower_gpu_density.py" "$root/crates/qulomb-core/src/kernels/density.rs" \
    > "$out/NativeDensityCell.lean"
cp "$unitary/UnitaryProof.lean" "$density/GpuDensityLayout.lean" "$out/"
cp "$here/Schedule.lean" "$out/CudaSchedule.lean"
cp "$here/"{Mixed,MixedCheck}.lean "$out/"
export LEAN_PATH="$out:$out/baseline"
(
    cd -- "$out"
    for module in NativeCudaMixed NativeDensityCell NativeUnitary GpuDensityLayout UnitaryProof \
        CudaSchedule Mixed; do
        lean -DwarningAsError=true -o "$module.olean" "$module.lean"
    done
    lean -DwarningAsError=true MixedCheck.lean
) | tee "$out/mixed.log"
if [[ ${2-} == --mixed-only ]]; then exit 0; fi
for mutant in stale-generic-descriptor swapped-upload-planes scalar-sign old-bank; do (
    cd -- "$out/$mutant"
    export LEAN_PATH="$PWD:$LEAN_PATH"
    lean -DwarningAsError=true -o NativeCudaMixed.olean NativeCudaMixed.lean
    if lean -DwarningAsError=true "$out/Mixed.lean" > lean.log 2>&1; then
        echo "CUDA mutant $mutant passed the mixed execution proof" >&2
        exit 1
    fi
    if [[ $mutant == scalar-sign ]]; then
        grep -F 'unsolved goals' lean.log
        grep -F 'case false' lean.log
    else
        grep -F 'not definitionally equal' lean.log
    fi
    if [[ $mutant == old-bank ]]; then
        grep -F 'finished.scratch' lean.log
    fi
    if [[ $mutant == swapped-upload-planes ]]; then
        row=$(awk '/^theorem generic_row / {inside=1} inside && /^  rfl$/ {print NR; exit}' "$out/Mixed.lean")
        grep -F "Mixed.lean:$row:" lean.log
    fi
); done

python3 -B "$here/check_terminal_probability.py" "$root" "$out/terminal-probability"
