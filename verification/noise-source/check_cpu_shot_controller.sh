#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 1 && ( $# != 2 || "$2" != --selected-kraus ) ]]; then
    echo "usage: $0 NEW_OUTPUT [--selected-kraus]" >&2
    exit 2
fi
selected=${2:-}
root=$(cd "$(dirname -- "$0")/../.." && pwd)
here="$root/verification/noise-source"
[[ "$(uname -sm)" == "Linux x86_64" ]]
[[ "$(charon version)" == '0.1.341 (f981ec142c425fd41aa6b1087112af0cb55c9409)' ]]
[[ "$(charon toolchain-version)" == 'nightly-2026-11-25' ]]
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Use the existing pinned Mathlib dependencies}"
if [[ -n "$selected" ]]; then
    [[ "$(aeneas -version)" == 'aeneas nightly-2026.12.15-b89ab1e' ]]
fi
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
{
    git -C "$root" show -s --format='%H %T %P'
    git -C "$root" status --porcelain
    charon version
    charon toolchain-version
    lean --version
    if [[ -n "$selected" ]]; then aeneas -version; fi
} > "$out/source.txt"
export CARGO_NET_OFFLINE=true RUSTUP_AUTO_INSTALL=0
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 LEAN_NUM_THREADS=1
export CARGO_TARGET_DIR="$out/target" LEAN_PATH="$out:$LEAN_PATH"
unset RUSTUP_TOOLCHAIN RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
(
    cd "$root/crates/qulomb-core"
    RUST_LOG=warn charon cargo --preset=aeneas --sysroot=default \
        --start-from 'crate::simulator::trajectory::run_cpu' \
        --start-from 'crate::simulator::trajectory::terminal_outcome' \
        --start-from 'crate::simulator::trajectory::increment_count' \
        --dest-file "$out/Controller.llbc" -- --locked --offline --lib --no-default-features
) > "$out/charon.log" 2>&1 || { cat "$out/charon.log" >&2; exit 1; }
python3 -IB "$here/lower_cpu_shot_controller.py" "$out/Controller.llbc" \
    > "$out/NativeCpuShotController.lean"
# Keep all compiled proofs in the evidence directory, not in the checkout.
cd "$out"
cp "$root/verification/pair-index/MeasurementSeed.lean" .
cp "$here/"{ConditionalPath,TrajectoryTerminal,CpuShotController}.lean .
for module in MeasurementSeed ConditionalPath TrajectoryTerminal CpuShotController NativeCpuShotController; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean"
done
cp "$here/CpuShotControllerCheck.lean" .
lean -DwarningAsError=true -o CpuShotControllerCheck.olean CpuShotControllerCheck.lean | tee typecheck.log
if grep -q sorryAx typecheck.log; then exit 1; fi

if [[ -n "$selected" ]]; then
    measurement="$root/verification/measurement-source"
    # Share the controller target and actual Controller.llbc. Preserve the
    # generic scanner boundary; full native selector/registration is not typed.
    (
        cd "$root/crates/qulomb-core"
        traj=crate::simulator::trajectory
        RUST_LOG=warn charon cargo --preset=aeneas --sysroot=default \
            --start-from "$traj::apply_channel" \
            --opaque "$traj::apply_kraus_f32" --opaque "$traj::apply_kraus_f64" \
            --opaque "$traj::normalize_f32" --opaque "$traj::normalize_f64" \
            --opaque "$traj::select_branch" --dest-file "$out/Actual.llbc" -- \
            --locked --offline --lib --no-default-features
        RUST_LOG=warn charon cargo --preset=aeneas --sysroot=default \
            --start-from 'crate::simulator::cpu::measurement::scan_distribution' \
            --dest-file "$out/ScanDistribution.llbc" -- --locked --offline --lib --no-default-features
    ) > selected-charon.log 2>&1 || { cat selected-charon.log >&2; exit 1; }
    mkdir Emit ScanDistribution
    aeneas -warnings-as-errors -backend lean Actual.llbc -dest Emit \
        -split-files -namespace SelectedNative -emit-json > selected-aeneas.log 2>&1
    aeneas -backend lean ScanDistribution.llbc -dest ScanDistribution \
        -split-files -namespace QulombScan > scan-aeneas.log 2>&1
    python3 -IB "$here/lower_cpu_kraus_selected.py" Controller.llbc Emit "$out"
    charon pretty-print Controller.llbc > Controller.txt
    {
        printf 'import FloatMeasurement\n\n'
        python3 -B "$measurement/lower_compensated.py" Controller.txt
    } > ActualAccumulator.lean
    cp "$root/verification/pair-index/MeasurementProbability.lean" .
    cp "$measurement/"{FloatMeasurement,ScanDistributionProof,ScanMathConnection}.lean .
    cp "$here/"{CpuKrausSelectedEndpoint,CpuKrausPreviewRoute,CpuKrausExactGrid,CpuKrausGridRoute}.lean .
    for module in PayloadTypes Actual/Types Actual/FunsExternal NativeSelectedPayload NativeSelectedRegistration \
        MeasurementProbability FloatMeasurement ActualAccumulator ScanDistribution/Types ScanDistribution/Funs \
        ScanDistributionProof ScanMathConnection CpuKrausSelectedEndpoint CpuKrausPreviewRoute CpuKrausExactGrid CpuKrausGridRoute; do
        lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
        if grep -q sorryAx "$module.log"; then exit 1; fi
    done
fi
