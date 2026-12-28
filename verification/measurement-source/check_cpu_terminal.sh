#!/usr/bin/env bash
# Focused composition over the existing measurement, scalar CPU, compact
# and locked NumPy proof outputs. LEAN_PATH supplies their pinned dependencies.
set -euo pipefail
[[ $# == 6 ]] || {
    echo "usage: $0 NEW_OUTPUT MEASUREMENT SCALAR COMPACT HOST NUMPY_SDIST" >&2
    exit 2
}
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
sampling="$root/crates/qulomb-core/src/simulator/cpu/sampling.rs"
compact="$root/verification/compact-boundary"
gate="$root/verification/gate-roundoff"
mkdir -- "$1"
out=$(realpath "$1")
measurement=$(realpath "$2")
scalar=$(realpath "$3")
codec=$(realpath "$4")
host=$(realpath "$5")
export LEAN_NUM_THREADS=1
lean --version | grep -F 'Lean (version 4.36.0,'
git -C "$root" log -1 --format='%H %T %P' > "$out/source.txt"
export LEAN_PATH="$out:$codec:$host:$scalar:$scalar/fusion:$scalar/plan:$measurement:${LEAN_PATH:?}"
# Replay the live source projections against the supplied ordinary evidence.
(
    cd "$root"
    sha256sum -c "$gate/fusion-assembly-source.sha256" "$gate/rotation-entry.sha256"
    sha256sum -c --strict <<'HASH'
74bd87b1cda8217e47db077410b171703bdff6d3e14707a51b0a88bb5e802cb3  crates/qulomb-core/src/simulator/reduction.rs
749ca1e333220740f48efdcfbfeda2e58449e7567eb210bc763137972fd04a5c  python/qulomb_quri/errors.py
HASH
)
(cd "$measurement"; sha256sum -c "$gate/mixed-gate-loop-artifacts.sha256")
for unit in CpuMixedExecution CpuMixedComplex CpuMixedSchedule; do
    cmp "$gate/$unit.lean" "$scalar/$unit.lean"
done
for unit in ProducerSource Consumer Producer Source Boundary FrameRows; do
    cmp "$compact/$unit.lean" "$codec/$unit.lean"
done
cmp "$here/TerminalRoutes.lean" "$codec/TerminalRoutes.lean"
cmp "$here/TerminalHistogram.lean" "$codec/TerminalHistogram.lean"
cmp "$host/TerminalRouteSource.lean" "$codec/TerminalRouteSource.lean"
for unit in TerminalPayload TerminalRoutes HostMultinomial; do
    cmp "$here/$unit.lean" "$host/$unit.lean"
done
python3 -B "$compact/check_source.py" "$root" | cmp - "$codec/ActualCompactBoundary.lean"
python3 -B "$compact/check_producer.py" "$root" | cmp - "$codec/ActualCompactProducer.lean"
python3 -B "$here/extract_terminal_payload.py" "$root" | cmp - "$host/TerminalPayloadSource.lean"
python3 -B "$here/lower_host_multinomial.py" "$root/uv.lock" "$6" "$out" > "$out/numpy.sha256"
cmp "$out/HostMultinomialSource.lean" "$host/HostMultinomialSource.lean"
PYTHONPATH="$root/verification/noise-source:$root/verification/pair-index" \
    python3 -B "$here/lower_cpu_shot_trace.py" "$measurement/CpuShotController.txt" |
    tee "$out/CpuShotTrace.lean" | cmp - "$measurement/CpuShotTrace.lean"
python3 -B "$here/lower_compensated.py" "$measurement/Accumulator.txt" --cpu-callback \
    > "$out/CpuMeasurementCallback.lean"
# Only expose the two private helpers in this temporary module. Their
# equations and the entire histogram theorem are rechecked unchanged.
sed 's/^private def /def /' "$here/TerminalRepeat.lean" > "$out/TerminalRepeat.lean"
cp "$here/"{HostMultinomial,TerminalCount,ActualRepeat,ScanDistributionProof,CpuTerminalOutcome}.lean "$out/"
cp "$gate/CpuMixedExecution.lean" "$out/"
cd "$out"
for unit in CpuMixedExecution ActualRepeat TerminalCount TerminalRepeat ScanDistributionProof \
    CpuShotTrace CpuMeasurementCallback HostMultinomialSource HostMultinomial; do
    lean -DwarningAsError=true -o "$unit.olean" "$unit.lean" > "$unit.log"
done

check() {
    local stage=$1 file=$2 rc=0
    mkdir "$stage"
    python3 -B "$here/lower_cpu_terminal.py" "$sampling" "$file" > "$stage/CpuTerminalSource.lean"
    (cd "$stage"; lean -DwarningAsError=true -o CpuTerminalSource.olean CpuTerminalSource.lean)
    LEAN_PATH="$out/$stage:$LEAN_PATH" lean -DwarningAsError=true CpuTerminalOutcome.lean \
        > "$stage/proof.log" 2>&1 || rc=$?
    echo "$rc" > "$stage/exit"
    if [[ $stage == reversed ]]; then
        [[ $rc == 1 ]]
        grep -Fx '(1, [(2, 1)])' "$stage/proof.log"
        grep -F 'sourcePairs read =' "$stage/proof.log"
        grep -F 'phaseRows = [(1, 1)]' "$stage/proof.log"
    else
        [[ $rc == 0 ]] || { cat "$stage/proof.log"; exit 1; }
        grep -Fx '(1, [(1, 1)])' "$stage/proof.log"
        grep -Fx 'checked CpuTerminal.ordered_terminal' "$stage/proof.log"
    fi
}
kernel="$root/crates/qulomb-core/src/kernels/probability.rs"
check stock "$kernel"
python3 -B "$here/extract_terminal_routes.py" "$root/python/qulomb_quri" "$sampling" |
    cmp - "$codec/TerminalRouteSource.lean"
sed 's/im\[ABSOLUTE_POS\]/im[len - 1 - ABSOLUTE_POS]/' "$kernel" > reversed.rs
check reversed reversed.rs
check restored "$kernel"
cmp stock/proof.log restored/proof.log
