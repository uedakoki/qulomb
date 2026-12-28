#!/usr/bin/env bash
set -euo pipefail
umask 077
if (($# != 1)); then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
wide=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
stage=$(dirname "$wide")
root=$(cd -- "$stage/../.." && pwd)
pair="$root/verification/pair-index"
mkdir -- "$1"
cd -- "$1"
lean --version | tee lean-version.txt
grep -q 'Lean (version 4\.36\.0,' lean-version.txt
git -C "$root" log -1 --format='%H %T %P' > source.txt
export LEAN_PATH="$PWD"
compile() {
    for mod; do
        lean -j1 -DwarningAsError=true -o "$mod.olean" "$mod.lean" | tee "$mod.log"
    done
}

# Admit the alternate well-typed narrow B bank only to the semantic proof,
# before whole-source pins. Reuse the actual dense-kernel lowering.
unitary="$root/verification/gpu-unitary-source"
density="$root/verification/noise-source"
python3 -B "$wide/lower_cuda_dense_between.py" "$root" > ActualCudaDenseBetween.lean
PYTHONPATH="$density" python3 -B "$unitary/lower_unitary.py" "$root/crates/qulomb-core/src/kernels/unitary.rs" > NativeUnitary.lean
python3 -B "$density/lower_gpu_density.py" "$root/crates/qulomb-core/src/kernels/density.rs" > NativeDensityCell.lean
cp "$wide/CudaDenseBank.lean" "$unitary/UnitaryProof.lean" "$density/GpuDensityLayout.lean" .
compile ActualCudaDenseBetween NativeUnitary NativeDensityCell GpuDensityLayout UnitaryProof CudaDenseBank
# Guard the live CUDA upload, dispatch, module and feature route only after
# the candidate's semantic check, so the stale-bank control reaches Lean.
python3 -B "$stage/lower_gpu_shot_handoff.py" "$root" --check-active-routes

# Project recognized descriptor order before pinning the full hosts below.
# A same-grammar reversal changes the independent observable key.
python3 -B "$stage/lower_shot_outcome_width.py" "$root" --descriptors > ActualShotDescriptors.lean
cp "$wide/Descriptor.lean" "$pair/Measurement.lean" .
compile ActualShotDescriptors Measurement Descriptor

# Check the reached host order before the existing strict source manifests;
# a reordered real read must fail on precedence, not merely on changed bytes.
python3 -B "$stage/lower_gpu_shot_publication.py" "$root" > ActualGpuShotPublication.lean
cp "$stage/GpuShotPublication.lean" .
compile ActualGpuShotPublication GpuShotPublication

# Compile the actual uniforms before any whole-host fingerprint.
export PYTHONPATH="$stage:$root/verification/noise-source:$pair"
python3 -B "$stage/lower_mid_measurement.py" "$root" > ActualMidMeasurement.lean
python3 -B "$wide/lower_mixed_seed.py" > ActualMixedSeed.lean
cp "$stage/"{MidMeasurement,MetalRaceHash}.lean "$wide/"{Draw,SeedCoordinates}.lean .
compile MidMeasurement ActualMidMeasurement MetalRaceHash Draw ActualMixedSeed SeedCoordinates

python3 -B "$stage/lower_gpu_shot_publication.py" "$root" --check-metal-source

PYTHONPATH="$stage" python3 -B "$wide/lower_rank.py" "$root" "$PWD"
cp "$wide/"{Grid,Rank,RankResult,WideProbability}.lean "$pair/MeasurementProbability.lean" .
# Compile the typed arithmetic before the older whole-source hash in the
# schedule check. A same-shaped changed borrow must fail for its semantics.
compile MeasurementProbability Grid ActualWideRank ActualGpuShotHandoff Rank WideProbability

python3 -B "$stage/check_cpu_shot_abi.py"
python3 -B "$stage/lower_shot_schedule.py" "$root" > ActualShotSchedule.lean
python3 -B "$stage/lower_shot_outcome_width.py" "$root" > ActualShotOutcomeWidth.lean
{
    head -n 1 "$pair/ShotCountKey.lean"
    python3 -B "$pair/extract_shot_boundary.py" "$root/python/qulomb/simulator.py"
    tail -n +2 "$pair/ShotCountKey.lean"
    python3 -B "$stage/lower_metal_wire.py" "$root"
    cat "$stage/MetalWire.lean"
} > ShotCountKey.lean
cp "$stage/"{MidMeasurementSource,MidFloat,MidSamplingLaw,ShotOutcomeWidth,GpuShotHandoff}.lean .
compile MidFloat MidSamplingLaw ShotCountKey
compile MidMeasurementSource ActualShotOutcomeWidth ShotOutcomeWidth
compile ActualShotSchedule GpuShotHandoff RankResult

# Reuse the existing source-bound active-plane model. Replaying a second
# measurement must consume the rounded stores and the newly ordered descriptor.
python3 -B "$stage/check_mid_float_source.py" "$root"
python3 -B "$stage/lower_gpu_shot_handoff.py" "$root" --trajectory > ActualGpuShotTrajectory.lean
cp "$stage/GpuShotTrajectory.lean" "$wide/Replay.lean" .
compile ActualGpuShotTrajectory GpuShotTrajectory Replay
python3 -B "$wide/lower_mixed_seed.py" --check
cp "$wide/"{MixedReplay,AdjacentConditional,MixedSeed}.lean .
compile MixedReplay AdjacentConditional MixedSeed

cp "$wide/CudaDenseBetween.lean" .
compile CudaDenseBetween
if grep -q sorryAx CudaDenseBetween.log; then exit 1; fi
