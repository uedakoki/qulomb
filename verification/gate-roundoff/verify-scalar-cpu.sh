#!/usr/bin/env bash
set -euo pipefail
umask 077
(( $# == 3 || $# == 4 )) || {
    echo "usage: $0 NEW_OUTPUT CPU_DENSE_PROOF_OUTPUT CPU_PAIR_PROOF_OUTPUT [MEASUREMENT_PROOF_OUTPUT]" >&2
    exit 2
}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
dense=$(cd -- "$2" && pwd)
pair=$(cd -- "$3" && pwd)
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib/Aeneas build}"
# The existing whole-file receipts cover the declarations enclosing the
# projected arithmetic and the live Rust/ABI gate and CPU plan entries.
(cd -- "$root"; sha256sum --check "$here/fusion-assembly-source.sha256" "$here/rotation-entry.sha256") |
    tee "$out/live-inputs.log"
if (( $# == 4 )); then
    # Consume the existing measurement extractor's real GateLoop, not its
    # cached .oleans or a caller-supplied replacement.
    shot=$(cd -- "$4" && pwd)
    (cd -- "$shot"; sha256sum --check "$here/mixed-gate-loop-artifacts.sha256") |
        tee "$out/gate-loop-inputs.log"
fi
bash "$here/verify-fusion-assembly.sh" "$out/fusion" "$dense" "$pair"
project="$root/verification/heterogeneous-plan-source"
measurement="$root/verification/measurement-source"
pair_source="$root/verification/pair-index/cpu-pair-source"
export LEAN_PATH="$out:$out/fusion:$out/plan:$dense:$dense/admission:$dense/admission/ordered-unitary:$LEAN_PATH"
export PYTHONPATH="$root/verification/noise-source"
python3 -B "$here/check_cpu_slices.py"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
# Rebuild the traversal over the same authenticated generated Funs/Types.
for unit in Step Coordinatization Compose Traversal Action Basis StateBuffers; do
    source="$pair_source/$unit.lean"
    [[ $unit != Coordinatization ]] || source="$root/verification/pair-index/PairIndex.lean"
    cmp "$source" "$pair/Pair/$unit.lean"
    cp -- "$source" "$out/fusion/Pair/$unit.lean"
    (cd -- "$out/fusion"; lean -DwarningAsError=true -o "Pair/$unit.olean" "Pair/$unit.lean")
done
cp -- "$root/verification/pair-index/ScalarAngle.lean" "$out/"
# PauliNumerics imports the same definitions via Pair.ScalarAngle.
# Share one module with the scalar CPU proof to avoid duplicate constants.
(cd -- "$out"; lean -DwarningAsError=true -o ScalarAngle.olean ScalarAngle.lean)
echo 'import ScalarAngle' > "$out/fusion/Pair/ScalarAngle.lean"
cp -- "$pair_source/"{PauliAction,PauliNumerics}.lean "$out/fusion/Pair/"
(
    cd -- "$out/fusion"
    for unit in ScalarAngle PauliAction PauliNumerics; do
        lean -DwarningAsError=true -o "Pair/$unit.olean" "Pair/$unit.lean"
    done
)
cp -- "$here/CpuRotationWalk.lean" "$out/"
cp -- "$here"/{CpuScalarRoundoff,CpuScalarPairCaller}.lean "$out/"
if (( $# == 4 )); then
    mkdir "$out/GateLoop"
    cp -- "$shot/GateLoop/"{Types,Funs}.lean "$out/GateLoop/"
    cp -- "$measurement/GateOrder.lean" "$project/CpuGateBoundary.lean" "$out/"
    cp -- "$root/verification/gpu-permutation-source/Permutation.lean" "$out/"
    cp -- "$pair_source/"{PlanTrace,PlanOrder}.lean "$out/fusion/Pair/"
    (cd -- "$out/fusion"
        for unit in PlanTrace PlanOrder; do
            lean -DwarningAsError=true -o "Pair/$unit.olean" "Pair/$unit.lean"
        done
    )
    cp -- "$here/"{FusionAssemblyCaller,CpuMixedSchedule,CpuMixedPermutation,CpuMixedSource,CpuMixedPair}.lean "$out/"
    cp -- "$here/"{CpuMixedGroup,CpuMixedComplex,CpuMixedExecution,CpuMixedContractCheck}.lean "$out/"
    cp -- "$project/"{CpuLoweringCount,CpuLoweringSetup,CircuitCall}.lean "$out/"
    cp -- "$here/"{CpuLoweringExecution,CpuInitialExecution,CpuLocalStores,CpuPlannedOutcome}.lean "$out/"
    PYTHONPATH="$root/verification/pair-index:$PYTHONPATH" python3 -B "$here/lower_cpu_outcome.py" "$root" "$out"
    python3 -B "$root/verification/pair-index/extract_initial_state_handoff.py" --cpu-module > "$out/CpuInitialState.lean"
    PYTHONPATH="$root/verification/pair-index:$PYTHONPATH" python3 -B "$project/cpu_raw_source.py" "$out"
    pair="$out/fusion"
else
    echo 'Measurement evidence not supplied: the mixed-lowered Rust execution proof is not run.'
fi
bash "$project/verify.sh" "$out/plan" "$pair" > "$out/plan.log"
python3 -B "$here/lower_scalar_cpu.py" "$root" --historical > "$out/NativeScalarCpu.lean"
(
    cd -- "$out"
    units=(NativeScalarCpu CpuRotationWalk CpuScalarRoundoff CpuScalarPairCaller)
    if [[ -d GateLoop ]]; then
        units+=(Permutation FusionAssemblyCaller GateLoop/Types GateLoop/Funs
            GateOrder CpuRaw CpuGateBoundary CpuMixedSchedule CpuMixedPermutation CpuMixedSource
            CpuMixedPair CpuMixedGroup CpuMixedComplex CpuMixedExecution
            CpuLoweringCount CpuLoweringSetup CpuLoweringExecution
            HostSnapshot CpuInitialState CpuInitialExecution CpuOutcomeHost
            NativeDiscard CircuitCall CpuLocalStores CpuPlannedOutcome CpuMixedContractCheck)
    fi
    # Preserve the older diagnostic checks for the auxiliary modules. Actual
    # contract endpoints are checked by Lean in CpuScalarPairCaller (both
    # modes) and CpuMixedContractCheck (four arguments), not by log format.
    allowed='propext|Classical\.choice|Quot\.sound'
    for unit in "${units[@]}"; do
        lean -DwarningAsError=true -o "$unit.olean" "$unit.lean" | tee "$unit.log"
        while IFS= read -r used; do
            [[ "$used" =~ ^($allowed)(,\ ($allowed))*$ ]] ||
                { echo "Unexpected proof axiom: $used" >&2; exit 1; }
        done < <(sed -n 's/^.* depends on axioms: \[\(.*\)\]$/\1/p' "$unit.log")
    done
)
