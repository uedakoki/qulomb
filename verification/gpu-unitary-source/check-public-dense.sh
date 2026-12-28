#!/usr/bin/env bash
# Reuse a trusted verify-cpu-dense output. The two bounded proofs may live separately.
set -euo pipefail
umask 077
(( $# == 2 || $# == 3 )) || { echo "usage: $0 NEW_OUTPUT DENSE [BOUNDED]" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
plan="$root/verification/heterogeneous-plan-source"
noise="$root/verification/noise-source"
pair="$root/verification/pair-index"
dense=$(cd -- "$2" && pwd)
bounded=$(cd -- "${3:-$2}" && pwd)
ordered="$dense/admission/ordered-unitary"
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
cd "$root"
git show -s --format='%H %T %P' > "$out/source.txt"
export PYTHONPATH="$noise:$pair:$plan" LEAN_NUM_THREADS=1
sha256sum -c verification/gate-roundoff/{fusion-assembly-source,rotation-entry}.sha256
python3 -B "$plan/lower.py" "$root" > "$out/NativePlan.lean"
python3 -B "$plan/cpu_raw_source.py" "$out"
python3 -B "$pair/extract_host_state_numbers.py" > "$out/HostSource.lean"
cmp "$out/CpuRaw.lean" "$dense/CpuRaw.lean"
python3 -B "$here/lower_cpu_dense.py" "$root" "$dense/Dense.llbc.txt" | cmp - "$dense/NativeCpuDense.lean"
python3 -B "$here/check_host.py" "$root"
python3 -B "$here/lower_unitary.py" crates/qulomb-core/src/kernels/unitary.rs | cmp - "$ordered/NativeUnitary.lean"
python3 -B "$noise/lower_gpu_density.py" crates/qulomb-core/src/kernels/density.rs | cmp - "$ordered/NativeDensityCell.lean"
cmp "$here/UnitaryProof.lean" "$ordered/UnitaryProof.lean"
cmp "$noise/GpuDensityLayout.lean" "$ordered/GpuDensityLayout.lean"
for unit in UnitaryAdmission CpuDenseRoundoff; do cmp "$here/$unit.lean" "$bounded/$unit.lean"; done
python3 -B "$here/public_dense_source.py" "$root" "$out" "$dense"
cat "$pair/ScalarAngle.lean" "$out/HostSource.lean" "$pair/HostStateNumbers.lean" \
    verification/state-ownership/RawPublication.lean > "$out/OwnedRawHost.lean"
cp "$plan"/{PlanModel,Refinement,CircuitOrderSpec,CpuOwnedUnitary}.lean "$out/"
cp "$here"/CpuDensePublic{,Check}.lean "$out/"
# Record exactly which precompiled inputs are reused, including the separate
# GateRoundoff location in verify-bounded-kraus output.
gate="$dense/admission"
if (( $# == 3 )); then gate="$bounded"; fi
sha256sum "$dense"/{Dense.llbc,Dense.llbc.txt,NativeCpuDense.olean,CpuRaw.olean} \
    "$dense/admission"/{NativeUnitaryGram,Kraus,GramError,GramTraceLink}.olean \
    "$ordered"/{NativeDensityCell,GpuDensityLayout,NativeUnitary,UnitaryProof}.olean \
    "$gate/GateRoundoff.olean" "$bounded"/{UnitaryAdmission,CpuDenseRoundoff}.olean \
    "$out"/{NativePlan,HostSource,CpuRaw,HostSnapshot,NativeDenseCall}.lean > "$out/inputs.sha256"
cd "$out"
export LEAN_PATH="$out:$bounded:$dense:$dense/admission:$ordered:${LEAN_PATH:?}"
for unit in HostSnapshot PlanModel NativePlan Refinement CircuitOrderSpec NativeCpuOwnedUnitary \
    OwnedRawHost CpuOwnedUnitary NativeDenseCall CpuDensePublic CpuDensePublicCheck; do
    lean -DwarningAsError=true -o "$unit.olean" "$unit.lean" | tee "$unit.log"
done

# Change only the order supplied to the run, retaining the caller fixture,
# matrix, input, precision, cache mode and expected public coordinates.
sed 's/\[g\] ket hit ready/[{g with a := g.b, b := g.a}] ket hit ready/' \
    CpuDensePublicCheck.lean > Swapped.lean
sed '/^      e.box$/s/e.box/e.wrap/; /^      e.wrap) := by$/s/e.wrap/e.box/' \
    CpuDensePublicCheck.lean > WrongOrder.lean
reject() {
    local rc=0
    lean -DwarningAsError=true "$1.lean" > "$1.log" 2>&1 || rc=$?
    echo "$rc" > "$1.status"
    [[ $rc == 1 ]]
    grep -F "$2" "$1.log"
}
reject Swapped "did not evaluate to \`true\`"
grep -F 'observe CpuRaw.Precision.f32 (ix 2 0)' Swapped.log
grep -F 'observe CpuRaw.Precision.f64 (ix 2 0)' Swapped.log
reject WrongOrder 'unsolved goals'
grep -F "e.wrap" WrongOrder.log
grep -F "e.box" WrongOrder.log
cp "$here/CpuDensePublicCheck.lean" Restored.lean
cmp CpuDensePublicCheck.lean Restored.lean
lean -DwarningAsError=true Restored.lean | tee Restored.log
