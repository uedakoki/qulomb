#!/usr/bin/env bash
set -euo pipefail
umask 077
if (($# != 2)); then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY AUTHENTIC_OFFLINE_EMIT_DIRECTORY" >&2
    exit 2
fi
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$stage/../.." && pwd)
wide="$stage/wide"
replay="$wide/replay"
emit=$(cd -- "$2" && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)

# Check the live integer sampler against the existing audited kernel row,
# without treating the stale remainder of the capture manifest as current.
(
    cd "$root"
    awk '$2 == "crates/qulomb-core/src/kernels/sampler.rs" { print; n++ }
         END { if (n != 1) exit 1 }' "$stage/terminal_source.sha256" | sha256sum -c -
)

# Reuse the current terminal-payload pins for the QURI draw and its immediate
# backend forwarding. An active source change must not keep the seed law green.
(
    cd "$root"
    for relative in python/qulomb_quri/{sampler,_sampling_backend}.py; do
        awk -v source="$relative" '$2 == source && $3 == "*" { print $1, $2; n++ }
             END { if (n != 1) exit 1 }' "$stage/terminal_payload_source.sha256" | sha256sum -c -
    done
)

# The public Simulator normalizes the drawn integer before native dispatch.
# Reuse its whole-file ABI pin so a late rebind cannot change the seed.
(
    cd "$root"
    awk '$2 == "python/qulomb/_simulator_input.py" { print; n++ }
         END { if (n != 1) exit 1 }' "$stage/cpu-shot-abi.sha256" | sha256sum -c -
)

# Reuse the actual schedule, writer, collapse and logical final status checks.
bash "$stage/check_mid_measurement.sh" "$out/mid" "$emit"
mkdir -- "$out/wide" "$out/models"
python3 -B "$replay/check_msl.py" "$emit" "$out/wide"
python3 -B "$replay/check_ptx.py" "$emit/wide-select-U64.ptx"

cd "$out/models"
export PYTHONPATH="$root/verification/noise-source:$root/verification/pair-index"
export LEAN_PATH="$PWD:$out/mid:${LEAN_PATH:?set the pinned Aeneas/Mathlib LEAN_PATH}"
python3 -B "$stage/lower_seeded_trace.py" "$PWD"
cp "$wide/Draw.lean" "$root/verification/pair-index/MeasurementSeed.lean" \
    "$stage/SeededMass.lean" "$stage/SeededTrace.lean" "$stage/MetalRaceIndependence.lean" .
python3 -B "$stage/lower_gpu_shot_publication.py" "$root" >ActualGpuShotPublication.lean
python3 -B "$stage/lower_gpu_shot_publication.py" "$root" --check-metal-source
cp "$stage/"{GpuShotPublication,NarrowSeededPublication}.lean .
for module in ActualSeededTrace Draw MeasurementSeed SeededMass SeededTrace MetalRaceIndependence \
    ActualGpuShotPublication GpuShotPublication NarrowSeededPublication; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean"
done
# Check the intended conclusions rather than merely the declaration names.
lean -DwarningAsError=true --stdin <<'LEAN'
import MetalRaceIndependence

open MetalRaceHash TerminalRaceReference
open scoped TerminalRaceReference

example (shot basis v : Lane) :
    (Finset.univ.filter fun seed : Lane => raw seed shot basis = v).card = 1 :=
  raw_word_once shot basis v

example (shot i j v : Lane) (ne : i ≠ j) (nonzero : v ≠ 0) (notOne : v ≠ 1) :
    let left := fun seed => code (raw seed shot i)
    let right := fun seed => code (raw seed shot j)
    ¬ (∀ x y,
      (Finset.univ.filter fun seed => left seed = x ∧ right seed = y).card * Fintype.card Lane =
        (Finset.univ.filter fun seed => left seed = x).card *
        (Finset.univ.filter fun seed => right seed = y).card) :=
  metal_codes_not_independent shot i j v ne nonzero notOne

example (seed : Lane) : seed ∈ numpyNativeSeeds ↔ seed.toNat < 2^32 - 1 :=
  native_seed_in_window seed

example : numpyNativeSeeds.card = 2^32 - 1 := native_seed_count

example (shot basis v : Lane) :
    (numpyNativeSeeds.filter fun seed => raw seed shot basis = v).card =
      if raw (0xffffffff#32 : Lane) shot basis = v then 0 else 1 :=
  native_raw_word_count shot basis v

example (shot i j : Lane) (ne : i ≠ j) :
    raw (0xffffffff#32 : Lane) shot i ≠ raw (0xffffffff#32 : Lane) shot j :=
  different_bases_cannot_reuse_raw_code (0xffffffff#32 : Lane) shot i j ne

example (shot i j v : Lane) (ne : i ≠ j) (nonzero : v ≠ 0) (notOne : v ≠ 1)
    (leftPresent : raw (0xffffffff#32 : Lane) shot i ≠ v)
    (rightPresent : raw (0xffffffff#32 : Lane) shot j ≠ v) :
    ¬ CountsIndependent
      (fun s : {s // s ∈ numpyNativeSeeds} => MetalRaceHash.code (raw s.val shot i))
      (fun s : {s // s ∈ numpyNativeSeeds} => MetalRaceHash.code (raw s.val shot j)) :=
  native_metal_codes_not_independent shot i j v ne nonzero notOne leftPresent rightPresent
LEAN
for probe in seeded-trace skip-certain; do
    # The GPU arithmetic leaf uses unsigned wrapping. This is a CPU probe, not a GPU run.
    rustc --edition=2021 -C overflow-checks=no --test "$probe.rs" -o "$probe"
done
./seeded-trace
if ./skip-certain >"$out/skip-certain.log" 2>&1; then
    echo "dropping the draw on a valid certain branch incorrectly passed" >&2
    exit 1
fi
grep -q 'valid_certain_measurement_uses_the_cursor_but_invalid_mass_does_not ... FAILED' \
    "$out/skip-certain.log"
echo "skipping the actual CPU certain-branch draw rejected"
