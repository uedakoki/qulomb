import GateRoundoff
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases

namespace GpuStoredPair

open GateRoundoff
open scoped BigOperators

/-- Scalar ABI entries for a row-major complex 2×2 matrix, and the two
input amplitudes in (loRe, loIm, hiRe, hiIm) order. -/
structure Term where
  coefficient : Fin 8
  amplitude : Fin 4
  negative : Bool

abbrev Row := Fin 4 → Term

def Term.factor (t : Term) (coeff : Fin 8 → ℚ) : ℚ :=
  if t.negative then -(coeff t.coefficient) else coeff t.coefficient

def Term.value (t : Term) (coeff : Fin 8 → ℚ) (state : Fin 4 → ℚ) : ℚ :=
  t.factor coeff * state t.amplitude

-- Independent complex multiplication expanded by input (not by the
-- compiler's rounding order): (a+bi)(u+vi) = (au-bv)+(av+bu)i.
def coefficient (c : Fin 8 → ℚ) (out input : Fin 4) : ℚ :=
  (![![c 0, -c 1, c 2, -c 3],
      ![c 1, c 0, c 3, c 2],
      ![c 4, -c 5, c 6, -c 7],
      ![c 5, c 4, c 7, c 6]] : Fin 4 → Fin 4 → ℚ) out input

def roundedRow (r : ℚ → Option ℚ) (row : Row)
    (coeff : Fin 8 → ℚ) (state : Fin 4 → ℚ) : Option ℚ :=
  fusedRow r
    ((row 0).factor coeff) (state (row 0).amplitude)
    ((row 1).factor coeff) (state (row 1).amplitude)
    ((row 2).factor coeff) (state (row 2).amplitude)
    ((row 3).factor coeff) (state (row 3).amplitude)

theorem sum_four (v : Fin 4 → ℚ) : (∑ i, v i) = v 0 + v 1 + v 2 + v 3 := by
  rw [show (Finset.univ : Finset (Fin 4)) = {0,1,2,3} by decide]
  simp
  ring

theorem rounded_row (f : Format) (row : Row) (c : Fin 8 → ℚ) (x : Fin 4 → ℚ)
    (K : ℚ) (p : ∀ j, |(row j).value c x| ≤ K)
    (headroom : 4*K + 3*f.quantum ≤ f.radius) :
    ∃ y, roundedRow f.round row c x = some y ∧
      Value f (∑ j, (row j).value c x) y (4*K) 4 := by
  obtain ⟨y, computed, bound⟩ := fusedRow_bound f (p 0) (p 1) (p 2) (p 3) headroom
  refine ⟨y, computed, ?_⟩
  simpa [sum_four, Term.value] using bound

/-- A placed output row exposes the original pair's four scalar inputs.
The caller supplying it must be the captured target/address owner. -/
def lifted {I : Type*} [Fintype I] [DecidableEq I]
    (c : Fin 8 → ℚ) (output : I → Fin 4) (input : I → Fin 4 → I)
    (i j : I) : ℚ :=
  ∑ t, if input i t = j then coefficient c (output i) t else 0

theorem lifted_action {I : Type*} [Fintype I] [DecidableEq I]
    (c : Fin 8 → ℚ) (o : I → Fin 4) (atIndex : I → Fin 4 → I)
    (x : I → ℚ) (i : I) :
    act (lifted c o atIndex) x i = ∑ j, coefficient c (o i) j * x (atIndex i j) := by
  simp only [act, lifted, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp [ite_mul]

-- The rounded stage result is the evaluation of a complete captured row,
-- not an assumed error bound. The pin narrows which emitted arithmetic is
-- interpreted; the rounding envelope/cast, decoded placements, and the
-- execution's agreement with that primitive on the owning pair are explicit.
theorem schedule_from_captured_rows {I : Type*} [Fintype I] [DecidableEq I]
    (rows : ℕ → Fin 4 → Row)
    (exactOrder : ∀ k i c x,
      (∑ j, (rows k i j).value c x) = ∑ j, coefficient c i j * x j)
    (coeff : ℕ → Fin 8 → ℚ)
    (out : ℕ → I → Fin 4) (input : ℕ → I → Fin 4 → I)
    (matrix : ℕ → I → I → ℚ) (ref stored : ℕ → I → ℚ)
    (gain K delta magn : ℕ → ℚ) (formats : ℕ → Format) (initial : ℚ)
    (initial₀ : 0 ≤ initial) (positive : ∀ k, 0 ≤ gain k)
    (delta₀ : ∀ k, 0 ≤ delta k) (magn₀ : ∀ k, 0 ≤ magn k)
    (start : ∀ i, |stored 0 i - ref 0 i| ≤ initial)
    (reference : ∀ k i, ref (k+1) i = act (matrix k) (ref k) i)
    (mass : ∀ k i, ∑ j, |matrix k i j| ≤ gain k)
    (change : ∀ k i, ∑ j, |lifted (coeff k) (out k) (input k) i j - matrix k i j| ≤ delta k)
    (bounded : ∀ k j, |stored k j| ≤ magn k)
    (terms : ∀ k i j, |(rows k (out k i) j).value (coeff k) (fun t => stored k (input k i t))| ≤ K k)
    (headroom : ∀ k, 4*K k + 3*(formats k).quantum ≤ (formats k).radius)
    (observed : ∀ k i, roundedRow (formats k).round (rows k (out k i)) (coeff k)
      (fun t => stored k (input k i t)) = some (stored (k+1) i)) :
    ∀ k i, |stored k i - ref k i| ≤
      total gain (fun n => 4 * (formats n).quantum + delta n * magn n) initial k := by
  apply checked_schedule matrix (fun k => lifted (coeff k) (out k) (input k))
    ref stored gain (fun k => 4*K k) delta magn (fun _ => 4) formats initial
    initial₀ positive delta₀ magn₀ start reference mass change bounded
  intro k i
  obtain ⟨y, computed, bound⟩ := rounded_row (formats k) (rows k (out k i)) (coeff k)
    (fun t => stored k (input k i t)) (K k) (terms k i) (headroom k)
  have result := Option.some.inj (computed.symm.trans (observed k i))
  subst y
  rwa [lifted_action, ← exactOrder k (out k i)]

end GpuStoredPair
