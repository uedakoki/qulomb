#!/usr/bin/env bash
# Verification-only: pinned local CPython files, no packages or device needed.
set -euo pipefail
umask 077
if (($# != 2 && $# != 5)); then
    echo "usage: $0 NEW_OUTPUT (WEIGHTED_OUTPUT | CPYTHON_SOURCE_DIR PYTHON_3_12_7 PYTHON_3_13_0 PYTHON_3_14_10)" >&2
    exit 2
fi
dir=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$dir/../.." && pwd)
sources=$(cd -- "$2" && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
contract="$dir/lower_python_weighted.py"
git -C "$root" show -s --format='%H %T %P' HEAD > "$out/source.txt"
lean --version | grep -F 'Lean (version 4.36.0,' > /dev/null
if (($# == 2)); then
    # Only the trusted arithmetic interface is reused. Rebuild all Qulomb projections.
    cp "$sources"/{ActualCPythonWeighted,PythonWeighted}.olean "$out/"
    (cd "$out" && sha256sum --strict -c - <<'SUMS'
282b291611fa6c45fcc4706b53e1bc8cf29ae9b1a70759d832c58d158af18334  ActualCPythonWeighted.olean
9ca6d830095416fea638afd4ef93eee85b456fcf08f985f33b4cbd24b92c31fc  PythonWeighted.olean
SUMS
    )
else
    python3 -B "$contract" "$root" "$sources" > "$out/ActualCPythonWeighted.lean"
fi
{
    cat "$root/verification/pair-index/ScalarAngle.lean"
    python3 -B "$dir/extract.py" "$root"
    cat "$root/verification/pair-index/WeightedReduction.lean"
} > "$out/WeightedReference.lean"
pair="$root/verification/pair-index"
cp "$pair/MeasurementProbability.lean" "$root/verification/measurement-source/FloatMeasurement.lean" \
    "$dir/PreparedCpuRoundoff.lean" "$out"
{
    printf 'import FloatMeasurement\nimport WeightedReference\nimport Lean.Elab.Command\nimport Lean.Util.CollectAxioms\n'
    python3 -B "$pair/extract_prepared_ownership.py" "$root/python/qulomb_quri/estimator.py" "$root"
    cat "$pair/"{PreparedOwnership,PreparedAccounting}.lean \
        "$dir/"{PreparedEgress,PreparedCallTrace,PauliReduction,RetainedCpuPauli}.lean
} > "$out/ActualRetainedCpu.lean"

if (($# == 5)); then
    for interpreter in "$3" "$4" "$5"; do
        "$interpreter" -B "$contract" "$root" --probe
    done | tee "$out/runtime.log"
    cut -d ' ' -f 1 "$out/runtime.log" | diff -u <(printf '%s\n' 3.12.7 3.13.0 3.14.10) -
    python3 -B "$contract" "$root" "$sources" --c-probe > "$out/compensation.c"
    cc -std=c99 -fno-fast-math -ffp-contract=off "$out/compensation.c" -o "$out/compensation"
    "$out/compensation" | tee "$out/real-c.log"
    sed 's/(total.hi - t) + x/(total.hi - t) + total.hi/' "$out/compensation.c" > "$out/compensation-mutant.c"
    cc -std=c99 -fno-fast-math -ffp-contract=off "$out/compensation-mutant.c" -o "$out/compensation-mutant"
    if "$out/compensation-mutant" > "$out/real-c-mutant.log"; then
        echo "corrupt correction unexpectedly passed" >&2
        exit 1
    fi
    grep -Fq 'ordered result' "$out/real-c-mutant.log"
    test "$(head -n1 "$out/real-c.log")" != "$(head -n1 "$out/real-c-mutant.log")"
fi
cp "$root/verification/gate-roundoff/GateRoundoff.lean" "$dir/PythonWeighted.lean" "$out"
cd -- "$out"
export LEAN_PATH="$out:$LEAN_PATH"
lean -DwarningAsError=true -o GateRoundoff.olean GateRoundoff.lean > gate-roundoff.log
lean -DwarningAsError=true -o WeightedReference.olean WeightedReference.lean > weighted-reference.log
if (($# == 5)); then
    lean -DwarningAsError=true -o ActualCPythonWeighted.olean ActualCPythonWeighted.lean
    lean -DwarningAsError=true -o PythonWeighted.olean PythonWeighted.lean | tee proof.log
    if grep -q sorryAx proof.log; then exit 1; fi
fi
lean -DwarningAsError=true -o MeasurementProbability.olean MeasurementProbability.lean
lean -DwarningAsError=true -o FloatMeasurement.olean FloatMeasurement.lean
lean -DwarningAsError=true -o ActualRetainedCpu.olean ActualRetainedCpu.lean > retained-cpu.log
lean -DwarningAsError=true -o PreparedCpuRoundoff.olean PreparedCpuRoundoff.lean | tee prepared-cpu-roundoff.log
if (($# == 2)); then exit 0; fi
# Consume the proven statements; names and axiom lists alone do not check their types.
lean -DwarningAsError=true --stdin PythonWeightedContract.lean <<'LEAN' | tee contract.log
import PythonWeighted

open PythonWeighted

example (terms : List (Pair × R)) :
    ((terms.map (fun (w, v) => (finiteProduct id w v).1)).sum,
     (terms.map (fun (w, v) => (finiteProduct id w v).2)).sum) =
      WeightedReduction.reference (terms.map (fun term => (term.2, 0))) (terms.map Prod.fst) :=
  exact_products_use_existing_weighted_reference terms

example (round : R → R) (terms : List R) :
    versionedLane 0 round terms = some (terms.sum + plainDrift round 0 terms) ∧
    versionedLane 1 round terms = some (terms.sum + plainDrift round 0 terms) := by
  have history : roundedFold round 0 terms = terms.sum + plainDrift round 0 terms := by
    simpa [roundedFold] using arbitrary_plain_history round 0 terms
  obtain ⟨first, second, _⟩ := pinned_cpython_patch_models round terms
  exact ⟨first.trans (congrArg some history), second.trans (congrArg some history)⟩

example (round : R → R) (terms : List R) (reference products drift final : R)
    (stepBudget : |terms.sum - reference| ≤ products)
    (residualBudget : compensationBudget round ⟨0,0⟩ terms ≤ drift)
    (nonnegative : 0 ≤ final)
    (roundBudget : let s := terms.foldl (compensatedStep round) ⟨0,0⟩
      |round s.value - s.value| ≤ final) :
    |finish round true (terms.foldl (compensatedStep round) ⟨0,0⟩) - reference| ≤
      products + drift + final :=
  bounded_compensated_weighted_lane round terms reference products drift final
    stepBudget residualBudget nonnegative roundBudget
LEAN

lean -DwarningAsError=true --stdin PreparedCpuPublicContract.lean <<'LEAN' | tee prepared-cpu-contract.log
import PreparedCpuRoundoff

open PreparedCpuRoundoff RetainedCpuPauli PythonWeighted PreparedOwnership

example (round : R → R) (p : Planes) (qs : List Nat) (i : Nat) :
    machineLeaf round p (.z qs) i =
      let sign := retainedZSign (qs.foldl (parityStep i) false)
      let (re, im) := p.amplitude i
      match p.precision with
      | .f32 => retainedZLeaf32 round sign re im
      | .f64 => retainedZLeaf64 round sign re im :=
  z_leaf_from_source round p qs i

example (round : R → R) (p : Planes) (word : PauliReduction.Word) (i : Nat) :
    machineLeaf round p (.general word) i =
      let (target, pr, pi) := word.foldl (direct i) (i, (1, 0))
      let (tr, ti) := p.amplitude target
      let (re, im) := p.amplitude i
      retainedPauliRoundedLeaf round tr ti re im pr pi :=
  general_leaf_from_source round p word i

example (round : R → R) (p : Planes) (b : Batch) (slot : Nat) :
    (b.visitedTerms[slot]?.map Reduction.word, (scores round p b)[slot]?) =
    (b.requestedWords[slot]?, b.visitedTerms[slot]?.map (roundedScore round p)) :=
  same_slot round p b slot

example {E : Type} (round : R → R) (limit key handle width : Nat) (closedError badCount : E)
    (before : Slot) (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (p : Planes) (same : stored handle = p)
    (select : before = ⟨some key, some handle⟩ ∨ before = ⟨none, none⟩ ∨
      ∃ previous old, before = ⟨some previous, some old⟩ ∧ previous ≠ key)
    (re : p.re.length = width) (im : p.im.length = width) (b : Batch)
    (weights : List Pair) (size : b.requestedWords.length = weights.length)
    (tr : ∀ r ∈ b.visitedTerms, ScalarTrace round p r) (version : Fin 3)
    (cleanup : Except E Unit) (zero : round 0 = 0) (idem : ∀ x, round (round x) = round x) :
    let answer := result round limit key closedError badCount before (.ok ()) (.ok handle)
      account stored b weights version (.ok ()) (.ok ()) cleanup (.ok ())
    let machine := scores round p b
    let ideal := WeightedReduction.reference
      (b.requestedWords.map (fun w => (PauliReduction.term p.amplitude (List.range width) w, 0)))
      weights
    answer.slot = ⟨some key, some handle⟩ ∧
      ∃ value, answer.value = .ok value ∧ ∀ part,
        some (components part value) =
          versionedLane version.val round (products round part weights machine) ∧
        |components part value - components part ideal| ≤
          ((weights.zip (machine.zip (visitRadii p b.visitedTerms tr))).map fun (w, s, ε) =>
            let c := components part w
            |c| * ε + |round (c * s) - c * s|).sum +
          sumRadius (SourceCPythonWeighted.nativeModes[version.val]?.getD false) round
            (products round part weights machine) := by
  simpa only [productsRadius, termRadius, List.map_map, Function.comp_def] using
    accepted_value limit key handle width closedError badCount before account stored p same
      select re im b weights size tr version cleanup zero idem

example {E : Type} (round : R → R) (limit key handle : Nat) (error badCount : E)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (b : Batch) (weights : List Pair) (version : Fin 3) (delivery cleanup wrap : Except E Unit) :
    let early := result round limit key error badCount ⟨some key, some handle⟩ (.ok ()) (.ok handle)
      account stored b weights version (.error error) delivery cleanup wrap
    let late := result round limit key error badCount ⟨some key, some handle⟩ (.ok ()) (.ok handle)
      account stored b weights version (.ok ()) (.error error) cleanup wrap
    (early.slot = ⟨none, none⟩ ∧ early.value = .error error) ∧
      (late.slot = ⟨none, none⟩ ∧ late.value = .error error) :=
  ⟨first_native_refusal limit key handle error badCount account stored b weights version delivery cleanup wrap,
   first_readback_refusal limit key handle error badCount account stored b weights version cleanup wrap⟩
LEAN
