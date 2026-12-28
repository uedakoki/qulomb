import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Rat.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace GpuDensityObservable
open scoped BigOperators
abbrev C := ℚ × ℚ

-- Independently specify the Pauli word by its basis action P|j⟩=phase(j)|target(j)⟩.
def pauliEntry (target : Nat → Nat) (phase : Nat → C) (row col : Nat) : C :=
  if row = target col then phase col else (0, 0)

def realProduct (a b : C) : ℚ := a.1 * b.1 - a.2 * b.2

def rawTrace (d : Nat) (rho : Nat → Nat → C) (target : Nat → Nat) (phase : Nat → C) : ℚ :=
  ∑ i ∈ Finset.range d, ∑ j ∈ Finset.range d, realProduct (pauliEntry target phase i j) (rho j i)

theorem trace_as_leaves (d : Nat) (rho : Nat → Nat → C) (target : Nat → Nat) (phase : Nat → C)
    (valid : ∀ j < d, target j < d) :
    rawTrace d rho target phase =
      ∑ j ∈ Finset.range d, realProduct (phase j) (rho j (target j)) := by
  unfold rawTrace
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j hj
  rw [Finset.sum_eq_single (target j)]
  · simp [pauliEntry]
  · intros i _ hi
    simp [pauliEntry, realProduct, hi]
  · intro hn
    exact (hn (Finset.mem_range.mpr (valid j (Finset.mem_range.mp hj)))).elim

theorem identity_is_raw_diagonal (d : Nat) (rho : Nat → Nat → C) :
    rawTrace d rho id (fun _ => (1, 0)) = ∑ j ∈ Finset.range d, (rho j j).1 := by
  rw [trace_as_leaves d rho id _ (by intro j h; exact h)]
  simp [realProduct]

def exactReduce : Nat → (Nat → ℚ) → ℚ
  | 0, leaf => leaf 0
  | n + 1, leaf => exactReduce n (fun i => leaf i + leaf (i + 2^n))

theorem pairwise_covers_each_leaf (n : Nat) (leaf : Nat → ℚ) :
    exactReduce n leaf = ∑ i ∈ Finset.range (2^n), leaf i := by
  induction n generalizing leaf with
  | zero => simp [exactReduce]
  | succ n ih =>
    rw [exactReduce, ih, Finset.sum_add_distrib, pow_succ, mul_two, Finset.sum_range_add]
    simp [Nat.add_comm]

-- For one pass every active lane writes its own left slot. Both reads are
-- inside the active input prefix; no other lane can modify its right read.
theorem pass_addresses (stride i j : Nat) (hi : i < stride) (hj : j < stride) :
    i + stride < 2 * stride ∧ i + stride ≠ j ∧ (i ≠ j → i + stride ≠ j + stride) := by
  omega

-- e describes the absolute-scale residual for each actual addition, indexed
-- by that pass's half length. It may value zero under exact arithmetic.
def withResidual (e : Nat → Nat → ℚ) : Nat → (Nat → ℚ) → ℚ
  | 0, leaf => leaf 0
  | n + 1, leaf =>
      withResidual e n (fun i => leaf i + leaf (i + 2^n) + e n i)

def residualTotal (e : Nat → Nat → ℚ) : Nat → ℚ
  | 0 => 0
  | n + 1 => residualTotal e n + ∑ i ∈ Finset.range (2^n), e n i

theorem aggregate_residual (e : Nat → Nat → ℚ) (n : Nat) (leaf : Nat → ℚ) :
    withResidual e n leaf = exactReduce n leaf + residualTotal e n := by
  induction n generalizing leaf with
  | zero => simp [withResidual, exactReduce, residualTotal]
  | succ n ih =>
    rw [withResidual, ih, exactReduce, residualTotal,
      pairwise_covers_each_leaf n (fun i => leaf i + leaf (i + 2^n) + e n i),
      pairwise_covers_each_leaf n (fun i => leaf i + leaf (i + 2^n)), Finset.sum_add_distrib]
    ring

def budget (ε : Nat → Nat → ℚ) := residualTotal ε

theorem residual_bound (e ε : Nat → Nat → ℚ)
    (localBound : ∀ n i, i < 2^n → |e n i| ≤ ε n i) (n : Nat) (leaf : Nat → ℚ) :
    |withResidual e n leaf - exactReduce n leaf| ≤ budget ε n := by
  rw [aggregate_residual, add_sub_cancel_left]
  unfold budget
  induction n with
  | zero => simp [residualTotal]
  | succ n ih =>
    rw [residualTotal, residualTotal]
    exact (abs_add_le _ _).trans (add_le_add ih
      ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi =>
        localBound n i (Finset.mem_range.mp hi))))

-- Slot zero is the unconditional identity reduction, not a hardcoded 1.
-- Nonidentity terms receive consecutive left-to-right slots starting at 1.
def slot (t : Option Nat) : Nat := t.elim 0 Nat.succ

theorem slots_distinct (a b : Option Nat) (h : slot a = slot b) : a = b := by
  cases a <;> cases b <;> simp_all [slot]

-- Relate the flat real/imag planes to the independent contraction only under
-- the caller's row-major representation of its finite stored input matrix.
theorem linked_trace (n : Nat) (rho : Nat → Nat → C) (target : Nat → Nat)
    (phase : Nat → C) (actual : Nat → ℚ) (valid : ∀ i < 2^n, target i < 2^n)
    (contributes : ∀ i < 2^n, actual i = realProduct (phase i) (rho i (target i))) :
    exactReduce n actual = rawTrace (2^n) rho target phase := by
  rw [trace_as_leaves _ _ _ _ valid, pairwise_covers_each_leaf]
  exact Finset.sum_congr rfl fun i hi => contributes i (Finset.mem_range.mp hi)

def addC (a b : C) : C := (a.1+b.1, a.2+b.2)
def scale (a : C) (x : ℚ) : C := (a.1*x, a.2*x)

def askTerms {T : Type} (terms : List (Option T × C)) : List T :=
  terms.filterMap fun t => t.1

-- Returning none models too few device slots; the theorem uses the exact
-- cardinality established by the ordered copy/readback contract.
def combine {T : Type} (trace : ℚ) : C → List (Option T × C) → List ℚ → Option C
  | acc, [], _ => some acc
  | acc, (none,w) :: rest, values => combine trace (addC acc (scale w trace)) rest values
  | acc, (some _,w) :: rest, x :: values => combine trace (addC acc (scale w x)) rest values
  | _, (some _,_) :: _, [] => none

theorem ordered_combine {T : Type} (trace : ℚ) (observe : T → ℚ)
    (terms : List (Option T × C)) (acc : C) :
    combine trace acc terms ((askTerms terms).map observe) =
      some (terms.foldl (fun acc (t,w) => addC acc (scale w (t.elim trace observe))) acc) := by
  induction terms generalizing acc with
  | nil => rfl
  | cons a rest ih =>
    obtain ⟨t,w⟩ := a
    cases t with
    | none =>
      simpa [askTerms, combine, Option.elim] using ih (addC acc (scale w trace))
    | some t =>
      simpa [askTerms, combine, Option.elim] using ih (addC acc (scale w (observe t)))

#print axioms trace_as_leaves
#print axioms identity_is_raw_diagonal
#print axioms pairwise_covers_each_leaf
#print axioms pass_addresses
#print axioms residual_bound
#print axioms slots_distinct
#print axioms linked_trace
#print axioms ordered_combine
end GpuDensityObservable
