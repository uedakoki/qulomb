#!/usr/bin/env bash
# Optional shot source refinement check. Never install or update tools/dependencies here.
set -euo pipefail

here=$(cd "$(dirname -- "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "x86_64 Linux required" >&2; exit 1; }
[[ "$(charon version)" == *f981ec142c425fd41aa6b1087112af0cb55c9409* ]] ||
    { echo "Pinned Charon required" >&2; exit 1; }
[[ "$(aeneas -version)" == 'aeneas nightly-2026.12.15-b89ab1e' ]] ||
    { echo "Pinned Aeneas required" >&2; exit 1; }
[[ "$(charon toolchain-version)" == 'nightly-2026-11-25' ]] ||
    { echo "Pinned Rust for extraction required" >&2; exit 1; }
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]] ||
    { echo "Pinned Lean required" >&2; exit 1; }
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed, pinned Aeneas backend and dependencies}"

out=$(mktemp -d "${TMPDIR:-/tmp}/qulomb-measurement-source.XXXXXXXX")
printf 'Evidence directory: %s\n' "$out"
{
    git -C "$root" log -1 --format='%H %T %P'
    git -C "$root" status --short
    sha256sum "$root/crates/qulomb-core/src/simulator/cpu/"{kernels,measurement,sampling,sequence}.rs
    sha256sum "$root/crates/qulomb-core/src/simulator/"{resource,plan,metal/sampling}.rs
    charon version
    aeneas -version
    lean --version
    rustc --version
} > "$out/source.txt"
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$out/target" RUSTUP_AUTO_INSTALL=0
export LEAN_PATH="$out:$LEAN_PATH"

cp "$root/verification/pair-index/"{Fusion,Measurement,MeasurementProbability,MeasurementSeed}.lean "$out/"
cd "$out"
for spec in 'Writer:measurement::write_measurement_outcome:QulombM011' \
    'RngUpdate:sampling::advance_rng:QulombRng' 'GateLoop:sequence::try_gates:GateLoop' \
    'ScanDistribution:measurement::scan_distribution:QulombScan' \
    'TryEachShot:sampling::try_each_shot:Qulomb_try_each_shot' \
    'ExistingCount:sampling::update_existing_count:QulombExistingCount' \
    'BasisCount:sampling::increment_terminal_basis_count:QulombBasisCount'; do
    module=${spec%%:*}
    rest=${spec#*:}
    function=${rest%:*}
    namespace=${spec##*:}
    mkdir "$module"
    (
        cd "$root/crates/qulomb-core"
        charon cargo --preset=aeneas --sysroot=default \
            --start-from "crate::simulator::cpu::$function" --dest-file "$out/$module.llbc" -- \
            --locked --offline --lib --no-default-features
    )
    aeneas -backend lean "$module.llbc" -dest "$module" -split-files -namespace "$namespace"
done

mkdir Geometry
(
    cd "$root/crates/qulomb-core"
    charon cargo --preset=aeneas --sysroot=default \
        --start-from 'crate::simulator::resource::MetalShotGrid::checked' \
        --start-from 'crate::simulator::resource::checked_metal_shot_elements' \
        --dest-file "$out/Geometry.llbc" -- --locked --offline --lib --no-default-features
)
aeneas -backend lean Geometry.llbc -dest Geometry -split-files -namespace MetalGeometry

(
    cd "$root/crates/qulomb-core"
    charon cargo --preset=aeneas --sysroot=default \
        --start-from 'crate::simulator::cpu::measurement::*' \
        --start-from 'crate::simulator::reduction::*' --dest-file "$out/Accumulator.llbc" \
        --print-llbc -- --locked --offline --lib --no-default-features
) > "$out/Accumulator.txt" 2> "$out/Accumulator.log"
{
    printf 'import FloatMeasurement\n\n'
    python3 -B "$here/lower_compensated.py" "$out/Accumulator.txt" --check-cpu-measurement
} > ActualAccumulator.lean
{
    src="$root/verification/pair-index/ShotCountKey.lean"
    head -n 1 "$src"
    python3 -B "$root/verification/pair-index/extract_shot_boundary.py" "$root/python/qulomb/simulator.py"
    tail -n +2 "$src"
} > ActualSourceKey.lean

python3 -B "$here/extract_terminal_routes.py" "$root/python/qulomb_quri" \
    "$root/crates/qulomb-core/src/simulator/cpu/sampling.rs" > TerminalRouteSource.lean

cp "$here/WriterExternal.lean" Writer/FunsExternal.lean
sed -e 's/Writer.Types/BasisCount.Types/' -e 's/open QulombM011/open QulombBasisCount/' \
    "$here/WriterExternal.lean" > BasisCount/FunsExternal.lean
{ sed -e 's/Writer.Types/Geometry.Types/' -e 's/open QulombM011/open MetalGeometry/' "$here/WriterExternal.lean";
  cat "$here/MetalGeometryExternal.lean"; } > Geometry/FunsExternal.lean
cp "$here/"{FloatMeasurement,FloatSourceLink,ScanDistributionProof,ScanMathConnection,ActualRepeat,ActualCount,TerminalCount,TerminalHistogram}.lean .
for f in Fusion Measurement MeasurementProbability MeasurementSeed Writer/Types Writer/FunsExternal Writer/Funs \
    RngUpdate/Types RngUpdate/Funs GateLoop/Types GateLoop/Funs ScanDistribution/Types ScanDistribution/Funs \
    TryEachShot/Types TryEachShot/Funs ExistingCount/Types ExistingCount/Funs \
    BasisCount/Types BasisCount/FunsExternal BasisCount/Funs TerminalHistogram TerminalCount TerminalRouteSource \
    Geometry/Types Geometry/FunsExternal Geometry/Funs \
    FloatMeasurement ActualAccumulator ActualSourceKey FloatSourceLink ScanDistributionProof ScanMathConnection ActualRepeat ActualCount; do
    lean -DwarningAsError=true -o "$f.olean" "$f.lean"
done
(
    cd "$root/crates/qulomb-core"
    RUST_LOG=error charon cargo --preset=aeneas --sysroot=default \
        --start-from 'crate::simulator::cpu::sampling::run_shots' \
        --dest-file "$out/CpuShotController.llbc" --print-llbc -- \
        --locked --offline --lib --no-default-features
) > "$out/CpuShotController.txt" 2> "$out/CpuShotController.log"
PYTHONPATH="$root/verification/noise-source:$root/verification/pair-index" \
    python3 -B "$here/lower_cpu_shot_trace.py" "$out/CpuShotController.txt" > CpuShotTrace.lean

python3 -B "$here/check_cpu_shot_abi.py" | tee cpu-shot-abi.log
python3 -B "$here/lower_compensated.py" "$out/Accumulator.txt" --cpu-callback > CpuMeasurementCallback.lean

PYTHONPATH="$root/verification/noise-source:$root/verification/pair-index" \
    python3 -B "$here/check_cpu_hadamard.py" "$out/cpu-hadamard.rs"
rustc --edition=2024 -O -Dwarnings "$out/cpu-hadamard.rs" -o "$out/cpu-hadamard"
"$out/cpu-hadamard" | tee "$out/cpu-hadamard.log"

for f in WriterProof SeedProof GateOrder EmittedKey StateSequence ActualHistogram MetalGeometry TerminalRepeat TerminalRoutes CpuShotTrace CpuClassicalAdmission CpuSeedMass SeededMass CpuHadamard CpuMultiTarget CpuMeasurementCallback; do
    if [[ "$f" != CpuShotTrace && "$f" != CpuMeasurementCallback ]]; then
        cp "$here/$f.lean" "$f.lean"
    fi
    case "$f" in
        WriterProof) goal=QulombM011.M011.replay_generated_writer_m011 ;;
        SeedProof) goal=actual_all_seeds_for_tick ;;
        GateOrder) goal=GateOrder.generated_gate_driver_first_failure ;;
        EmittedKey) goal=MeasurementConnection.emitted_key_after_generated_total ;;
        StateSequence) goal=CpuOrderedState.actual_driver_preserves_state_sequence ;;
        ActualHistogram) goal=ActualHistogram.generated_repeated_public_counts ;;
        MetalGeometry) goal=actual_grid_covers_active_and_idle ;;
        TerminalRepeat) goal=TerminalRepeat.terminal_replay_histogram ;;
        TerminalRoutes) goal=TerminalRoutes.native_standard_fallback_code ;;
        CpuClassicalAdmission) goal=CpuClassicalAdmission.measured_public_bits ;;
        CpuSeedMass) goal=CpuSeedMass.public_count_expectation ;;
        SeededMass) goal=SeededMass.missing_keys ;;
        CpuHadamard) goal=CpuHadamard.public_one_shot ;;
        CpuMultiTarget) goal=CpuMultiTarget.public_from_bins ;;
    esac
    if [[ "$f" != CpuShotTrace && "$f" != CpuMeasurementCallback ]]; then
        printf '\n#check %s\n#print axioms %s\n' "$goal" "$goal" >> "$f.lean"
    fi
    lean -DwarningAsError=true -o "$f.olean" "$f.lean" | tee "$f.log"
    allowed='propext|Classical\.choice|Quot\.sound'
    while IFS= read -r used; do
        [[ "$used" =~ ^($allowed)(,\ ($allowed))*$ ]] ||
            { echo "Unexpected proof axiom: $used" >&2; exit 1; }
    done < <(sed -n 's/^.* depends on axioms: \[\(.*\)\]$/\1/p' "$f.log")
done

# The same generated GateLoop is also the raw CPU direct controller's driver.
# Link both actual precision closures and the checked state publication.
plan="$root/verification/heterogeneous-plan-source"
PYTHONPATH="$root/verification/pair-index:$root/verification/noise-source" \
    python3 -B "$plan/cpu_raw_source.py" "$out"
cp -- "$plan/"{CircuitOrderSpec,CpuGateBoundary}.lean .
for module in CpuRaw CircuitOrderSpec CpuGateBoundary; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
    if grep -q sorryAx "$module.log"; then exit 1; fi
done

# Prove the same returned planes support the next observed bit order;
# compute the second compensated norm before the public sparse histogram.
# SelectedScale is shared with the Kraus verifier, not copied into source.
cp "$root/verification/noise-source/SelectedScale.lean" .
cp "$here/"{CpuCollapseSurvivor,CpuRemeasure,CpuRemeasureCheck,CpuShotClosure}.lean .
for module in SelectedScale CpuCollapseSurvivor CpuRemeasure CpuRemeasureCheck CpuShotClosure; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
    while IFS= read -r used; do
        [[ "$used" =~ ^($allowed)(,\ ($allowed))*$ ]] ||
            { echo "Unexpected proof axiom: $used" >&2; exit 1; }
    done < <(sed -n 's/^.* depends on axioms: \[\(.*\)\]$/\1/p' "$module.log")
done

# Check the general generated-driver result separately from the finite witness.
lean -DwarningAsError=true "$here/CpuShotPublicationCheck.lean"
lean -DwarningAsError=true "$here/CpuShotWriterProbe.lean"

# Use the same generated measurement callback, writer and histogram for a
# nonempty or empty ordinary gate block between reached measurements.
cp "$here/"{JointMeasurement,CpuJointMeasurement}.lean .
lean -DwarningAsError=true -o JointMeasurement.olean JointMeasurement.lean
lean -DwarningAsError=true -o CpuJointMeasurement.olean CpuJointMeasurement.lean
lean -DwarningAsError=true "$plan/CpuGateResume.lean"

# CNOT/SWAP use the same f32/f64 exact-copy leaf as the scalar verifier.
# Only their reviewed kernel and dispatch source is a new input to this check.
roundoff="$root/verification/gate-roundoff"
awk '$2 == "crates/qulomb-core/src/gate.rs" || $2 == "crates/qulomb-core/src/simulator/cpu/kernels.rs"' \
    "$roundoff/rotation-entry.sha256" "$roundoff/fusion-assembly-source.sha256" >joint-permutation-source.sha256
[[ "$(wc -l <joint-permutation-source.sha256)" == 2 ]]
(cd "$root"; sha256sum -c "$out/joint-permutation-source.sha256")
PYTHONPATH="$roundoff:$root/verification/noise-source" python3 -B - "$root" > NativeScalarCpu.lean <<'PYTHON'
import sys
from pathlib import Path

from lower_scalar_cpu import KERNELS, _barrier_stages

kernels = (Path(sys.argv[1]) / KERNELS).read_text()
print("import Std", "namespace NativeScalarCpu", *_barrier_stages(kernels),
      "end NativeScalarCpu", sep="\n")
PYTHON
cp "$roundoff/"{GateRoundoff,CpuMixedSchedule,CpuMixedPermutation}.lean .
cp "$root/verification/gpu-permutation-source/Permutation.lean" "$here/CpuJointMass.lean" .
for module in GateRoundoff NativeScalarCpu Permutation CpuMixedSchedule CpuMixedPermutation CpuJointMass; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
done
