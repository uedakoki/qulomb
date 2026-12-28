#!/usr/bin/env bash
set -euo pipefail
umask 077
(( $# == 2 )) || { echo "usage: $0 NEW_OUTPUT_DIRECTORY (PAIR_EVIDENCE|--basis-only)" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
if [[ $2 != --basis-only ]]; then pair=$(cd -- "$2" && pwd); fi
export PYTHONPATH="$root/verification/pair-index:$root/verification/noise-source"
export TMPDIR="$out/tmp"
mkdir -- "$TMPDIR"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"

# Source-bound basis and size admission share the normal raw boundary, but
# can run without a translated Pair archive or a Rust compiler.
basis="$out/basis"
python3 -B "$here/cpu_basis_source.py" "$basis"
for phase in stock wrong-precision wrong-clear restored; do
    input="$phase"
    if [[ $phase == restored ]]; then input=stock; fi
    dir="$basis/$input"
    cp "$here/CpuRawBasis.lean" "$dir/"
    (
        cd -- "$dir"
        LEAN_PATH="$dir" lean -DwarningAsError=true -o ActualCpuBasis.olean ActualCpuBasis.lean
        status=0
        LEAN_PATH="$dir" lean -DwarningAsError=true CpuRawBasis.lean > "$basis/$phase.log" 2>&1 || status=$?
        printf '%s\n' "$status" > "$basis/$phase.status"
        case "$phase" in
            stock|restored) [[ "$status" == 0 ]] ;;
            wrong-precision)
                [[ "$status" == 1 ]]
                grep -F 'ActualCpuBasis.resourceUses64' "$basis/$phase.log"
                ;;
            wrong-clear)
                [[ "$status" == 1 ]]
                grep -F 'ActualCpuBasis.clearIndex' "$basis/$phase.log"
                ;;
        esac
    )
done
if [[ $2 == --basis-only ]]; then exit 0; fi
export LEAN_PATH="$out/stock:$pair${LEAN_PATH:+:$LEAN_PATH}"
(cd -- "$pair"; sha256sum --check "$root/verification/gate-roundoff/fusion-pair-artifacts.sha256")
cmp "$root/verification/pair-index/cpu-pair-source/PlanOrder.lean" "$pair/Pair/PlanOrder.lean"
cmp "$root/verification/pair-index/cpu-pair-source/StateBuffers.lean" "$pair/Pair/StateBuffers.lean"
python3 -B "$here/cpu_raw_source.py" "$out/stock"
python3 -B "$root/verification/gate-roundoff/lower_cpu_outcome.py" "$root" "$out/stock"
python3 -B "$here/lower.py" "$root" > "$out/stock/NativePlan.lean"
cp "$here"/{CpuRawJoin,CpuRawNative,PlanModel,Refinement,CircuitOrderSpec,CircuitCall}.lean "$out/stock/"
(
    cd -- "$out/stock"
    for module in CpuRaw HostSnapshot CpuOutcomeHost CpuRawJoin CpuRawNative \
        PlanModel NativePlan Refinement CircuitOrderSpec NativeDiscard CircuitCall; do
        lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
        if grep -q sorryAx "$module.log"; then exit 1; fi
    done
)
for class in stock empty-direct zero-start swallow; do
    if [[ $class != stock ]]; then
        python3 -B "$here/cpu_raw_source.py" "$out/$class" --mutation "$class"
    fi
    CPU_RAW_DISCARD="$out/$class/discard.rs" \
    CPU_RAW_CONTROLLER="$out/$class/controller.rs" \
        CPU_RAW_INITIAL_STATE="$out/$class/initial_state.rs" \
        rustc --edition 2024 "$here/cpu_raw_probe.rs" -o "$out/$class/probe"
    if [[ $class == stock ]]; then
        "$out/stock/probe" | tee "$out/stock/probe.log"
        continue
    fi
    case $class in
        swallow)
            if "$out/swallow/probe" > "$out/swallow/probe.log" 2>&1; then exit 1; fi
            grep -F 'discard lost first reserve error' "$out/swallow/probe.log"
            continue ;;
        empty-direct) goal='case f32.direct'; failure='original payload lost' ;;
        zero-start) goal="CpuRaw.current_invocation_input' depends on axioms: [sorryAx]"
                    failure='invocation input lost for 5' ;;
    esac
    if lean -DwarningAsError=true "$out/$class/CpuRaw.lean" > "$out/$class/lean.log" 2>&1; then
        echo "actual $class escaped the Lean controller relation" >&2
        exit 1
    fi
    grep -F "$goal" "$out/$class/lean.log" >/dev/null
    if "$out/$class/probe" > "$out/$class/probe.log" 2>&1; then
        echo "actual $class escaped the CPU cutout" >&2
        exit 1
    fi
    grep -F "$failure" "$out/$class/probe.log"
done

# Drop only the propagation operator from the actual discard wrapper.
(
    cd -- "$out/swallow"
    export LEAN_PATH="$PWD:$LEAN_PATH"
    lean -DwarningAsError=true -o NativeDiscard.olean NativeDiscard.lean
    if lean -DwarningAsError=true "$here/CircuitCall.lean" > lean.log 2>&1; then
        echo "discard swallowed an execution error" >&2
        exit 1
    fi
    grep -F "case failed" lean.log
)
lean -DwarningAsError=true "$out/stock/CircuitCall.lean" > "$out/restored.log"
cmp "$out/stock/CircuitCall.log" "$out/restored.log"
