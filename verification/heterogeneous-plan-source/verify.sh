#!/usr/bin/env bash
set -euo pipefail
umask 077
(( $# == 1 || $# == 2 )) || { echo "usage: $0 NEW_OUTPUT_DIRECTORY [EXISTING_PAIR_EVIDENCE]" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
lean_version=$(lean --version)
[[ $lean_version == 'Lean (version 4.36.0,'* ]] || { echo "Lean 4.36.0 required" >&2; exit 1; }
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
export PYTHONPATH="$root/verification/noise-source"
export LEAN_PATH="$out${LEAN_PATH:+:$LEAN_PATH}"
printf '%s\n' "$lean_version" > "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
cp -- "$here"/{CircuitOrderSpec,PlanModel,Refinement,OptimizerContractCheck}.lean "$out/"
python3 -B "$here/lower.py" "$root" > "$out/NativePlan.lean"
(
    cd -- "$out"
    for unit in CircuitOrderSpec PlanModel NativePlan Refinement OptimizerContractCheck; do
        lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
    done
    cat <<'LEAN' > Assumptions.lean
import OptimizerContractCheck
#print axioms OptimizerContractCheck.collected_refines_order
#print axioms Refinement.does_not_cross_boundary
#print axioms Refinement.active_segment
#print axioms Refinement.fused_payload_reaches_lowering
#print axioms Refinement.f64_exec_source_order
#print axioms Refinement.first_failure
#print axioms Refinement.optimized_terminal_state
#print axioms Refinement.bounds_by_route
LEAN
    lean -DwarningAsError=true Assumptions.lean | tee assumptions.txt
    if grep -q sorryAx assumptions.txt; then exit 1; fi
)
if (( $# == 2 )); then
    pair=$(cd -- "$2" && pwd)
    cmp -- "$root/verification/pair-index/cpu-pair-source/PlanTrace.lean" "$pair/Pair/PlanTrace.lean"
    cp -- "$here/CollectBridge.lean" "$out/"
    (
        cd -- "$out"
        LEAN_PATH="$pair:$LEAN_PATH" lean -DwarningAsError=true -o CollectBridge.olean CollectBridge.lean
        printf 'import CollectBridge\n#print axioms CollectBridge.rust_collect_and_projected_next\n' > BridgeAssumptions.lean
        LEAN_PATH="$pair:$LEAN_PATH" lean -DwarningAsError=true BridgeAssumptions.lean | tee bridge-assumptions.txt
    )
else
    echo 'Pair evidence not supplied: replayed the projection and math, not the Aeneas collect bridge.'
fi

for variant in cursor eligibility f64 first-error accessor gpu-borrow; do
    bad="$out/wrong-$variant"
    mkdir -p -- "$bad/crates/qulomb-core"
    cp -R -- "$root/crates/qulomb-core/src" "$bad/crates/qulomb-core/"
    cp -- "$here/Refinement.lean" "$bad/"
    python3 -B - "$bad/crates/qulomb-core/src" "$variant" <<'PY'
import sys
from pathlib import Path

path, old, new = {
    "gpu-borrow": ("simulator/gpu.rs", "operations.as_deref(),", "None,"),
    "cursor": ("simulator/fusion/planner.rs", "            start + 1,", "            start + 2,"),
    "eligibility": ("simulator/fusion/planner.rs",
                    "&& capability.supports_diagonal_gate(gate)",
                    "|| capability.supports_diagonal_gate(gate)"),
    "f64": ("simulator/fusion/assembly.rs", "run.source_gates()\n                            .iter()",
            "run.source_gates()\n                            .iter().rev()"),
    "accessor": ("simulator/fusion/planner.rs",
        "        &self.source_gates\n", "        &self.source_gates[1..]\n"),
    "first-error": ("simulator/plan.rs",
        "let initial_state = ValidatedInitialState::validate(options, backend, len)?;\n"
        "        validate_gate_capabilities(circuit, backend)?;",
        "validate_gate_capabilities(circuit, backend)?;\n"
        "        let initial_state = ValidatedInitialState::validate(options, backend, len)?;"),
}[sys.argv[2]]
file = Path(sys.argv[1]) / path
source = file.read_text()
assert source.count(old) == 1
file.write_text(source.replace(old, new))
PY
    if [[ $variant == gpu-borrow ]]; then
        if python3 -B "$here/lower.py" "$bad" > "$bad/NativePlan.lean" 2> "$bad/lower.log"; then
            echo "GPU plan omission escaped" >&2; exit 1
        fi
        grep -F 'sequential owned Vec or its exact borrowed callback changed' "$bad/lower.log"
        continue
    fi
    python3 -B "$here/lower.py" "$bad" > "$bad/NativePlan.lean"
    (
        cd -- "$bad"
        LEAN_PATH="$bad:$LEAN_PATH" lean -DwarningAsError=true -o NativePlan.olean NativePlan.lean
        if LEAN_PATH="$bad:$LEAN_PATH" lean -DwarningAsError=true Refinement.lean > lean.log 2>&1; then
            echo "$variant semantic mutation escaped" >&2; exit 1
        fi
        printf '%s: ' "$variant"
        grep -m1 -E 'Tactic .* failed|unsolved goals|Not a definitional equality|proved that the proposition' lean.log
    )
done
