#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 || $# == 2 ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
noise="$root/verification/noise-source"
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib packages}"
out=$1
mkdir "$out"
out=$(cd "$out" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
# A named-body extraction can still see cfg-disabled source. Reuse the
# existing whole-file pin for the CPU kernel that selects and casts the pair.
(cd "$root"
    awk '$2 == "crates/qulomb-core/src/simulator/cpu/kernels.rs" { print; n++ }
         END { if (n != 1) exit 1 }' verification/gate-roundoff/fusion-assembly-source.sha256 |
        sha256sum --strict --check
) | tee "$out/cpu-active-source.log"
PYTHONPATH="$noise" python3 -B "$here/admission.py" "$root" "$out" | tee "$out/admission.log"
# Bind the active generic launch and coefficient selectors independently of
# the historical compiler receipt. Require one reviewed row per dependency.
(
    cd "$root"
    core=crates/qulomb-core/src
    for file in gate.rs kernels/{unitary,two_qubit}.rs simulator/{plan,metal/dispatch,runtime/cuda/{execution,kernels,resource}}.rs; do
        awk -v file="$core/$file" '$2 == file { print; n++ } END { if (n != 1) exit 1 }' \
            verification/gate-roundoff/rotation-entry.sha256 verification/raw-gpu-geometry/admission.sha256
    done | sha256sum --strict --check
) | tee "$out/generic-active-source.log"
mkdir "$out/ordered-unitary"
python3 -B "$root/verification/gate-roundoff/check_cpu_named.py" | tee "$out/cpu-coefficients.log"
bash "$here/check-ordered-kernel.sh" "$out/ordered-unitary" --shared-host | tee "$out/ordered-unitary.log"
if (($# == 2)); then
    bash "$here/verify.sh" "$out/legacy" "$2" | tee "$out/legacy.log"
fi

export LEAN_PATH="$out:$out/ordered-unitary:$LEAN_PATH"
for name in Kraus GramError GramTraceLink; do
    lean -DwarningAsError=true -o "$out/$name.olean" "$noise/$name.lean"
done
lean -DwarningAsError=true -o "$out/GateRoundoff.olean" \
    "$root/verification/gate-roundoff/GateRoundoff.lean"
(cd "$out"; lean -DwarningAsError=true -o NativeUnitaryGram.olean NativeUnitaryGram.lean)
lean -DwarningAsError=true -o "$out/UnitaryAdmission.olean" "$here/UnitaryAdmission.lean" | tee "$out/lean.log"
if grep -q sorryAx "$out/lean.log"; then
    exit 1
fi
# Independently consume the complete conclusions (not declaration names).
lean -DwarningAsError=true --stdin <<'LEAN' | tee "$out/bound-contract.log"
import UnitaryAdmission
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open scoped BigOperators
open UnitaryAdmission

example : unitaryGenericRepresentation .cpu32 true = some .narrow ∧
    unitaryGenericRepresentation .cpu64 false = some .widen ∧
    unitaryGenericRepresentation .metal32 true = some .narrow ∧
    unitaryGenericRepresentation .cuda32 false = some .same ∧
    unitaryGenericRepresentation .cuda32 true = some .narrow := ⟨rfl, rfl, rfl, rfl, rfl⟩

example {E : Type} (e : E) (backend : UnitaryBackend) (f64 : Bool)
    (cast : ℚ → ℚ) (xy : ℚ × ℚ) :
    selectedGeneric (.error e) backend f64 cast xy = .error (.original e) := rfl

example (cast : ℚ → ℚ) (xy : ℚ × ℚ) :
    selectedGeneric (.ok () : Except Unit Unit) .cuda32 true cast xy =
      .ok (cast xy.1, cast xy.2) := rfl

-- A small error bound alone cannot distinguish applying the cast from omitting it.
example (cast : ℚ → ℚ) (xy : ℚ × ℚ) :
    selectedGeneric (.ok () : Except Unit Unit) .cpu32 true cast xy =
      .ok (cast xy.1, cast xy.2) ∧
    selectedGeneric (.ok () : Except Unit Unit) .metal32 true cast xy =
      .ok (cast xy.1, cast xy.2) := ⟨rfl, rfl⟩

example {I S R : Type} [DecidableEq I] [Lean.Grind.CommSemiring R]
    (basis : Finset I) (spectators : Finset S) (star : R → R)
    (u : Kraus.Mat I R) (v : S → I → R) (re im : R → ℚ)
    (zero : re 0 = 0) (radd : ∀ a b, re (a+b) = re a + re b)
    (mr : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mi : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (sr : ∀ a, re (star a) = re a) (si : ∀ a, im (star a) = -im a)
    (sz : star 0 = 0) (sa : ∀ a b, star (a+b) = star a + star b)
    (sm : ∀ a b, star (a*b) = star a * star b)
    (ε : ℚ) (ε₀ : 0 ≤ ε)
    (cells : ∀ i ∈ basis, ∀ j ∈ basis,
      FiniteGramEntry
        (re (NoiseGramTraceLink.gram basis.toList star [u] i j) - (if i=j then 1 else 0))
        (im (NoiseGramTraceLink.gram basis.toList star [u] i j)) ε) :
    |∑ s ∈ spectators, ((∑ i ∈ basis,
      ((re (Kraus.act basis.toList u (v s) i)) ^ 2 + (im (Kraus.act basis.toList u (v s) i)) ^ 2)) -
      (∑ i ∈ basis, (re (v s i) ^ 2 + im (v s i) ^ 2)))| ≤
      2*ε*basis.card * ∑ s ∈ spectators, ∑ i ∈ basis, (re (v s i) ^ 2 + im (v s i) ^ 2) :=
  admitted_stored_norm basis spectators star u v re im zero radd mr mi sr si sz sa sm ε ε₀ cells

example {I : Type} (r : ℚ → Option ℚ)
    (nonneg : ∀ a b, 0 ≤ a → r a = some b → 0 ≤ b)
    (add : ∀ a b q, 0 ≤ a → 0 ≤ b → r (a+b) = some q → a ≤ q ∧ b ≤ q)
    (square : ∀ a q, 2 ≤ |a| → r (a*a) = some q → 4 ≤ q)
    (rows : List I) (columns : Finset I) (row : I) (rowMem : row ∈ rows)
    (source : I → I → ℚ × ℚ) (input actualRow : I → ℚ × ℚ)
    (cells : ∀ j ∈ columns, DiagonalTrace r (rows.map fun i => source i j))
    (cast : ℚ → ℚ) (δ : ℚ) (δ₀ : 0 ≤ δ) (narrow : ∀ x, |x| < 2 → |cast x-x| ≤ δ)
    (backend : UnitaryBackend) (f64 : Bool)
    (selected : ∀ j ∈ columns,
      selectedGeneric (.ok () : Except Unit Unit) backend f64 cast (source row j) = .ok (actualRow j)) :
    |columns.sum (fun j => (actualRow j).1*(input j).1 - (actualRow j).2*(input j).2) -
      columns.sum (fun j => (source row j).1*(input j).1 - (source row j).2*(input j).2)|
      ≤ δ * columns.sum (fun j => |(input j).1| + |(input j).2|) ∧
    |columns.sum (fun j => (actualRow j).1*(input j).2 + (actualRow j).2*(input j).1) -
      columns.sum (fun j => (source row j).1*(input j).2 + (source row j).2*(input j).1)|
      ≤ δ * columns.sum (fun j => |(input j).1| + |(input j).2|) :=
  admitted_generic_row r nonneg add square rows columns row rowMem source input actualRow
    cells cast δ δ₀ narrow backend f64 selected

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``stored_norm, ``admitted_stored_norm, ``admitted_generic_row] do
    let extra := (← Lean.collectAxioms name).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do Lean.throwError m!"unexpected unitary admission axiom: {extra.toList}"
LEAN
mkdir "$out/negative"
cp "$out/WrongUnitaryGram.lean" "$out/negative/NativeUnitaryGram.lean"
(cd "$out/negative"; lean -DwarningAsError=true -o NativeUnitaryGram.olean NativeUnitaryGram.lean)
if LEAN_PATH="$out/negative:$LEAN_PATH" lean -DwarningAsError=true "$here/UnitaryAdmission.lean" \
    > "$out/negative/lean.log" 2>&1; then
    echo 'Incorrect imaginary Gram term passed Lean' >&2
    exit 1
fi
grep -F 'unitaryGramIm32' "$out/negative/lean.log"
