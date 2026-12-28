#!/usr/bin/env bash
# Optional source proof. Use the same preinstalled, isolated tools as measurement-source.
set -euo pipefail
root=$(cd "$(dirname -- "$0")/../.." && pwd)
here="$root/verification/noise-source"
[[ "$(uname -sm)" == "Linux x86_64" ]]
[[ "$(charon version)" == *f981ec142c425fd41aa6b1087112af0cb55c9409* ]]
[[ "$(charon toolchain-version)" == 'nightly-2026-11-25' ]]
[[ "$(aeneas -version)" == 'aeneas nightly-2026.12.15-b89ab1e' ]]
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Aeneas backend and dependencies}"
out=$(mktemp -d "${TMPDIR:-/tmp}/qulomb-noise.XXXXXXXX")
printf 'Evidence directory: %s\n' "$out"
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$out/target" RUSTUP_AUTO_INSTALL=0
export LEAN_PATH="$out:$LEAN_PATH"
python3 -B "$here/check_cpu_trace_source.py" "$root" > "$out/NativeCpuTrace.lean"
python3 -B "$here/lower_cpu_trajectory.py" --kraus-weights "$root" > "$out/NativeCpuKrausWeight.lean"
[[ $# == 0 || ($# == 1 && $1 == --cpu-history-only) ]]
dependencies=$LEAN_PATH

cpu_history_replay() (
    cd "$out"
    # Keep the standalone density gate Charon-free. Its checked projection and
    # mathematical endpoint are reused here by the fresh generated replay.
    LEAN_PATH="$dependencies" bash "$here/check_density_sampler.sh" "$out/cpu-history" --cpu-history-only
    cmp Schedule.lean cpu-history/Schedule.lean
    cmp Kraus.lean cpu-history/Kraus.lean
    LEAN_PATH="$out:$out/cpu-history:$dependencies" \
        lean -DwarningAsError=true "$here/CpuDensityHistoryReplay.lean"
)

cd "$root/crates/qulomb-core"
mkdir "$out/Noise"
charon cargo --preset=aeneas --sysroot=default \
    --start-from 'crate::simulator::density::try_schedule' \
    --start-from 'crate::simulator::density::embed_local' \
    --start-from 'crate::simulator::cpu::sampling::advance_rng' --dest-file "$out/Noise.llbc" -- \
    --locked --offline --lib --no-default-features
if [[ ${1:-} == --cpu-history-only ]]; then
    cd "$out"
    aeneas -backend lean Noise.llbc -dest Noise -split-files -namespace Noise
    python3 -B "$here/extract.py" "$root/python/qulomb_quri/_density_noise.py" > Schedule.lean
    cp "$here/"{Kraus,Control}.lean .
    for unit in Noise/Types Noise/Funs Schedule Kraus Control; do
        lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
    done
    cpu_history_replay
    exit 0
fi
charon cargo --preset=aeneas --sysroot=default \
    --start-from 'crate::simulator::cpu::kernels::complex_mul_f32' \
    --start-from 'crate::simulator::cpu::kernels::complex_mul_f64' \
    --start-from 'crate::simulator::trajectory::select_branch' \
    --dest-file "$out/Products.llbc" --print-llbc -- --locked --offline --lib --no-default-features \
    > "$out/Products.txt" 2> "$out/Products.build.log"
charon cargo --preset=aeneas --sysroot=default \
    --start-from 'crate::simulator::cpu::measurement::scan_distribution' \
    --dest-file "$out/ScanDistribution.llbc" -- --locked --offline --lib --no-default-features
charon cargo --preset=aeneas --sysroot=default \
    --start-from 'crate::simulator::density::kraus_blocks' \
    --start-from 'crate::simulator::density::two_sided_cells' \
    --start-from 'crate::simulator::density::visit_diagonal' \
    --start-from 'crate::simulator::trajectory::select_and_collapse' \
    --dest-file "$out/Block.llbc" -- --locked --offline --lib --no-default-features
charon cargo --preset=aeneas --sysroot=default \
    --start-from 'crate::simulator::density::try_each_gram_pair' \
    --dest-file "$out/Grid.llbc" -- --locked --offline --lib --no-default-features
charon cargo --preset=aeneas --sysroot=default \
    --start-from 'crate::simulator::density::validate_kraus_channel_values' \
    --dest-file "$out/Admission.llbc" --print-llbc -- --locked --offline --lib --no-default-features \
    > "$out/Admission.txt" 2> "$out/Admission.build.log"
cd "$out"
aeneas -backend lean Noise.llbc -dest Noise -split-files -namespace Noise
mkdir ScanDistribution Block Grid
aeneas -warnings-as-errors -backend lean Grid.llbc -dest Grid -split-files -namespace Grid
aeneas -warnings-as-errors -backend lean Block.llbc -dest Block -split-files -namespace Block
aeneas -backend lean ScanDistribution.llbc -dest ScanDistribution -split-files -namespace QulombScan
python3 -B "$here/extract.py" "$root/python/qulomb_quri/_density_noise.py" > Schedule.lean
python3 -B "$here/lower_product.py" Products.txt > Products.lean
python3 -B "$here/lower_admission.py" Admission.txt > NativeGram.lean
python3 -B "$here/check_gram_caller.py" Admission.txt
python3 -B "$here/negative_gram_caller.py" Admission.txt
{
    printf 'import FloatMeasurement\n\n'
    python3 -B "$root/verification/measurement-source/lower_compensated.py" Products.txt
} > ActualAccumulator.lean
cp "$root/verification/pair-index/MeasurementProbability.lean" .
cp "$root/verification/measurement-source/"{FloatMeasurement,FloatSourceLink,ScanDistributionProof,ScanMathConnection}.lean .
cp "$here/"{Kraus,Control,ProductProof,TraceBounds,LayoutProof,BranchLink,BlockProof,BlockAlgebra,DiagonalProof,DiagonalTrace,TrajectoryProof,Ensemble,GramError,LocalTrace,AdmissionBudget,GramGrid,ActualSplit,BasisSplit,MachineReindex,PredicateLink,ForwardError,AdmissionTrace,GramTraceLink,AcceptedCpuTrace,DensityEffects}.lean .
for f in Noise/Types Noise/Funs Schedule Kraus Products \
    MeasurementProbability FloatMeasurement ActualAccumulator FloatSourceLink \
    Block/Types Block/Funs BlockProof DiagonalProof \
    Grid/Types Grid/Funs GramError LocalTrace TraceBounds AdmissionBudget \
    NativeGram LayoutProof ActualSplit BasisSplit PredicateLink \
    ScanDistribution/Types ScanDistribution/Funs ScanDistributionProof ScanMathConnection NativeCpuTrace; do
    lean -DwarningAsError=true -o "$f.olean" "$f.lean"
done
printf '\n#check Schedule.replay\n#check Schedule.visit_mixture\n' >> Control.lean
lean -DwarningAsError=true -o Control.olean Control.lean | tee control.log
cpu_history_replay
printf '\n#check NoiseProduct.source32_finite_error\n#check NoiseProduct.same_rounded_product\n#check NoiseProduct.gram_accumulated_error\n' >> ProductProof.lean
printf '\n#check NoiseBranch.actual_retains_scan\n' >> BranchLink.lean
printf '\n#check NoiseBlock.actual_accumulates_channel\n' >> BlockAlgebra.lean
printf '\n#check NoiseDiagonal.actual_raw_trace_bound\n' >> DiagonalTrace.lean
printf '\n#check NoiseTrajectory.actual_protocol\n' >> TrajectoryProof.lean
printf '\n#check NoiseEnsemble.sequence_observable\n' >> Ensemble.lean
printf '\n#check NoiseGramGrid.successful_grid_checks_every_entry\n' >> GramGrid.lean
printf '\n#check NoiseAdmissionTrace.local_trace_after_admission\n' >> AdmissionTrace.lean
printf '\n#check NoiseGramTraceLink.trace_defect_reads_gram\n' >> GramTraceLink.lean
printf '\n#check NoiseMachineReindex.native_basis_sum\n' >> MachineReindex.lean
printf '\n#check NoiseForwardError.observed_interval\n' >> ForwardError.lean
for proof in ProductProof BranchLink BlockAlgebra DiagonalTrace Ensemble GramGrid AdmissionTrace GramTraceLink; do
    lean -DwarningAsError=true "$proof.lean"
done
lean -DwarningAsError=true -o TrajectoryProof.olean TrajectoryProof.lean
lean -DwarningAsError=true -o MachineReindex.olean MachineReindex.lean
cp "$here/"{CpuKrausWeight,CpuKrausWeightCheck}.lean .
lean -DwarningAsError=true -o NativeCpuKrausWeight.olean NativeCpuKrausWeight.lean
lean -DwarningAsError=true -o CpuKrausWeight.olean CpuKrausWeight.lean | tee cpu-kraus-weight.log
lean -DwarningAsError=true CpuKrausWeightCheck.lean
if grep -q sorryAx cpu-kraus-weight.log; then exit 1; fi
lean -DwarningAsError=true -o ForwardError.olean ForwardError.lean
lean -DwarningAsError=true AcceptedCpuTrace.lean | tee accepted-cpu-trace.log
lean -DwarningAsError=true DensityEffects.lean | tee density-effects.log
if grep -q sorryAx accepted-cpu-trace.log density-effects.log; then exit 1; fi

# The existing trajectory gate builds the typed arithmetic/source consumers.
# Only the CPU draw projection is imported from the measurement lowerer;
# no measurement fixture, emitted GPU program, or new runner is needed here.
(
    cd "$root"
    RUSTUP_TOOLCHAIN=1.99.1 bash "$here/check_trajectory_state_path.sh" "$out/trajectory"
)
export LEAN_PATH="$out:$out/trajectory:$out/trajectory/action:$out/trajectory/terminal:$LEAN_PATH"
PYTHONPATH="$here:$root/verification/measurement-source:$root/verification/pair-index" \
    python3 -B - "$root" > NativeCpuSeed.lean <<'PY'
import hashlib
import sys
from pathlib import Path

from lower_gpu_density import extract, squash
from lower_seeded_trace import cpu_rng_source

root = Path(sys.argv[1])
path = "crates/qulomb-core/src/simulator/cpu/sampling.rs"
text = (root / path).read_text()
manifest = (root / "verification/noise-source/trajectory_host.manifest").read_text()
for name in ("initialize_rng", "advance_rng", "next_random"):
    source = extract(text, name)
    expected = f"{hashlib.sha256(source.encode()).hexdigest()} {path} {name}"
    if sum(" ".join(line.split()) == expected for line in manifest.splitlines()) != 1:
        raise ValueError(f"unreviewed CPU trajectory RNG seam: {name}")
some = "ifletSome(seed)=seed{returnOk(seed);}"
if ("{" + some) not in squash(extract(text, "initialize_rng")):
    raise ValueError("CPU explicit seed no longer returns before entropy")
_, lowered = cpu_rng_source("source")
print(
    "import Std\nnamespace NativeCpuSeed\n"
    "def explicit (s : BitVec 64) := s\n" + lowered + "end NativeCpuSeed"
)
PY
cp "$root/verification/pair-index/MeasurementSeed.lean" .
for module in NativeCpuSeed MeasurementSeed; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean"
done
cp "$here/"{CpuTrajectorySchedule,CpuTrajectorySeeded,CpuTrajectoryScheduleCheck,CpuTrajectorySeededCheck}.lean .
lean -DwarningAsError=true -o CpuTrajectorySchedule.olean CpuTrajectorySchedule.lean | tee cpu-schedule.log
lean -DwarningAsError=true -o CpuTrajectorySeeded.olean CpuTrajectorySeeded.lean | tee cpu-seeded.log
lean -DwarningAsError=true CpuTrajectoryScheduleCheck.lean
lean -DwarningAsError=true CpuTrajectorySeededCheck.lean
if grep -q sorryAx cpu-schedule.log cpu-seeded.log; then
    exit 1
fi

# Conditional CPU Kraus event, including the checked first-error/seed split.
# Specialized callback, numeric primitive and ABI correspondence remain open.
cp "$here/"{CpuKrausPreview,CpuKrausComposition,CpuKrausCompositionCheck}.lean .
lean -DwarningAsError=true -o CpuKrausPreview.olean CpuKrausPreview.lean | tee cpu-kraus-preview.log
lean -DwarningAsError=true -o CpuKrausComposition.olean CpuKrausComposition.lean | tee cpu-kraus-composition.log
lean -DwarningAsError=true CpuKrausCompositionCheck.lean
if grep -q sorryAx cpu-kraus-preview.log cpu-kraus-composition.log; then
    exit 1
fi

# Selected CPU Kraus: the same represented scratch rows and ordered norm feed
# scalar normalization, then both plane stores under typed local FP premises.
for module in SelectedScale SelectedStore CpuKrausStoreJoin; do
    cp "$here/$module.lean" .
    lean -DwarningAsError=true -o "$module.olean" "$module.lean" | tee "$module.log"
done
cp "$here/CpuKrausStoreCheck.lean" .
lean -DwarningAsError=true CpuKrausStoreCheck.lean
if grep -q sorryAx SelectedScale.log SelectedStore.log CpuKrausStoreJoin.log; then
    exit 1
fi
