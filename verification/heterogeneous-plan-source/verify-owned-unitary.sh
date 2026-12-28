#!/usr/bin/env bash
set -euo pipefail
umask 077
if (($# != 1)); then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
density="$here/../noise-source"
unitary="$here/../gpu-unitary-source"
export PYTHONPATH="$density"
export LEAN_NUM_THREADS=1
version=$(lean --version)
[[ $version == 'Lean (version 4.36.0,'* ]] || { echo 'Lean 4.36.0 required' >&2; exit 1; }
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
python3 -B "$here/lower_owned_unitary.py" "$root" "$out"
python3 -B "$here/lower.py" "$root" > "$out/NativePlan.lean"
bash "$unitary/check-ordered-kernel.sh" "$out" --shared-host
cp -- "$here/"{PlanModel,Refinement,CircuitOrderSpec,CpuOwnedUnitary}.lean "$out/"
cd -- "$out"
export LEAN_PATH="$out"
for module in PlanModel NativePlan \
    Refinement CircuitOrderSpec NativeCpuOwnedUnitary OwnedRawHost CpuOwnedUnitary; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean" > "$module.log"
done

# Consume the public lane and first refusal by their types, not their names.
cat > OwnedUnitaryContract.lean <<'LEAN'
import CpuOwnedUnitary
import Lean.Util.CollectAxioms
import Lean.Elab.Command

open CpuOwnedUnitary RawPublication

example (g : Matrix) (basis : Nat) :
    NativeCpuOwnedUnitary.diagonalSlot basis g.targets =
      localRow g basis * rank g + localRow g basis :=
  source_slot g basis

example (g : Matrix) (distinct : g.targets.Nodup)
    (input : Nat → Amplitude) (n x : Nat)
    (valid : ∀ q ∈ g.targets, q < n) (inside : x < 2^n) :
    NativeUnitary.execute (2^n) (rank g) x (g.targets.map (1 <<< ·))
      0 (· + ·) (· - ·) (· * ·) g.coefficient input =
      some (x, applyExact g input x) :=
  shared_exact g distinct input n x valid inside

example (program : List Matrix) (storedDiagonal : Matrix → Bool) (input : Nat → Amplitude)
    (n i : Nat) (active : i < 2^n)
    (admitted : ∀ g, storedDiagonal g = true → g.targets.Nodup ∧ diagonal g) :
    let policy := fun g => NativeCpuOwnedUnitary.ownerRoute (storedDiagonal g) g.targets.length
    let result := (Refinement.collect policy program).foldl
      blockAction input
    let re := List.ofFn (n := 2^n) (fun k => (result k.val).1)
    let im := List.ofFn (n := 2^n) (fun k => (result k.val).2)
    let run : Unit → Except Unit (List Rat × List Rat) := fun _ => .ok (re, im)
    ∃ host, sourcePublish (.ok ()) run (fun _ => .ok ()) 2 id = .ok host ∧
      host.length = 2^n ∧
      host[i]? = some (CircuitOrderSpec.execute (fun state g => applyExact g state) program input i) :=
  published_mixed_plan program storedDiagonal input n i active admitted

example (step : (List Rat × List Rat) → G → Except E (List Rat × List Rat))
    (visited tail : List G) (bad : G) (initial reached : List Rat × List Rat)
    (first : E) (reserve : Nat → Except E Unit) (translate : E → F)
    (before : CircuitOrderSpec.executeChecked step visited initial = .ok reached)
    (failure : step reached bad = .error first) :
    sourcePublish (.ok initial)
      (fun state => CircuitOrderSpec.executeChecked step
        (NativeCpuOwnedUnitary.gateWalk (visited ++ bad :: tail)) state)
      reserve 2 translate = .error (translate first) :=
  ordered_failure_no_publication step visited tail bad initial reached first reserve translate 2
    before failure

example (g : Matrix) (input : Nat → Amplitude) (basis : Nat)
    (distinct : g.targets.Nodup) :
    applyExact g input basis =
      sumColumns (rank g) fun col =>
        ScalarAngle.phaseMul
          (g.coefficient (NativeCpuOwnedUnitary.coefficientSlot (localRow g basis) (rank g) col))
          (input (NativeCpuOwnedUnitary.genericAddress (liftIndex g basis 0) col g.targets)) :=
  generic_source_row g input basis distinct

example (gates : List Matrix) (input : Nat → Amplitude) :
    (NativeCpuOwnedUnitary.gateWalk gates).foldl (fun state g => applyExact g state) input =
      CircuitOrderSpec.execute (fun state g => applyExact g state) gates input :=
  source_direct_order gates input

open Lean Elab Command in
run_cmd do
  for name in [``shared_exact, ``writer, ``in_place_rows, ``in_place_exact, ``in_place_program,
      ``source_slot, ``generic_source_address, ``two_target_source_address,
      ``planned_matrix_phase, ``larger_keeps_generic_gate, ``generic_source_row,
      ``source_direct_order, ``published_mixed_plan,
      ``ordered_failure_no_publication] do
    let axioms ← Lean.collectAxioms name
    for assumption in axioms do
      unless assumption == ``propext || assumption == ``Classical.choice || assumption == ``Quot.sound do
        throwError "{name} has unexpected axiom {assumption}"
LEAN
lean -DwarningAsError=true OwnedUnitaryContract.lean > OwnedUnitaryContract.log

cd swapped
export LEAN_PATH="$PWD:$out"
lean -DwarningAsError=true -o NativeCpuOwnedUnitary.olean NativeCpuOwnedUnitary.lean
if lean -DwarningAsError=true ../CpuOwnedUnitary.lean > wrong-slot.log 2>&1; then
    echo 'Swapped diagonal slots passed Lean' >&2
    exit 1
fi
grep -m 1 "Tactic \`rfl\` failed" wrong-slot.log
