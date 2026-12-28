-- GF-001: matrices are row-major; amplitudes are ordered (low, high) as in SV-001.
namespace Fusion

open Lean.Grind

abbrev Matrix (R : Type) := (R × R) × (R × R)

variable {R : Type} [Semiring R]

def act (a : Matrix R) (v : R × R) : R × R :=
  (a.1.1 * v.1 + a.1.2 * v.2, a.2.1 * v.1 + a.2.2 * v.2)

def mul (b a : Matrix R) : Matrix R :=
  ((b.1.1 * a.1.1 + b.1.2 * a.2.1, b.1.1 * a.1.2 + b.1.2 * a.2.2),
   (b.2.1 * a.1.1 + b.2.2 * a.2.1, b.2.1 * a.1.2 + b.2.2 * a.2.2))

-- A then B on the same pair, with exact equality (no quotient by phase).
theorem same_target (a b : Matrix R) (v : R × R) :
    act (mul b a) v = act b (act a v) := by
  simp only [act, mul, Semiring.left_distrib, Semiring.right_distrib, Semiring.mul_assoc,
    Semiring.add_assoc, AddCommMonoid.add_left_comm]

/-- info: 'Fusion.same_target' depends on axioms: [propext] -/
#guard_msgs in
#print axioms same_target

section ArbitraryWidth

-- Any register width is represented by choosing the bit-index type I.
variable {I : Type} [DecidableEq I]

def sequenceMatrix : List (Matrix R) → Matrix R
  | [] => ((1, 0), (0, 1))
  | gate :: rest => mul (sequenceMatrix rest) gate

def setBit (index : I → Bool) (target : I) (bit : Bool) : I → Bool :=
  fun q => if q = target then bit else index q

def applyAt (target : I) (matrix : Matrix R) (state : (I → Bool) → R)
    (index : I → Bool) : R :=
  let pair := act matrix (state (setBit index target false), state (setBit index target true))
  if index target then pair.2 else pair.1

private theorem setBit_other {first second : I} (h : first ≠ second)
    (index : I → Bool) (bit : Bool) :
    setBit index first bit second = index second := by
  simp [setBit, Ne.symm h]

private theorem setBit_swap {first second : I} (h : first ≠ second)
    (index : I → Bool) (x y : Bool) :
    setBit (setBit index first x) second y = setBit (setBit index second y) first x := by
  funext q
  simp only [setBit]
  by_cases hf : q = first <;> by_cases hs : q = second
  · exact (h (hf.symm.trans hs)).elim
  all_goals simp [hf, hs, h, Ne.symm h]

theorem different_targets {S : Type} [CommSemiring S] {first second : I} (h : first ≠ second)
    (a b : Matrix S) (state : (I → Bool) → S) :
    applyAt second b (applyAt first a state) = applyAt first a (applyAt second b state) := by
  funext index
  simp only [applyAt, setBit_other h, setBit_other (Ne.symm h), ← setBit_swap h index, act]
  cases index first <;> cases index second <;> simp <;> grind

private theorem setBit_same (index : I → Bool) (target : I) (x y : Bool) :
    setBit (setBit index target x) target y = setBit index target y := by
  funext i
  by_cases h : i = target <;> simp [setBit, h]

private theorem applyAt_same_target (target : I) (a b : Matrix R) (state : (I → Bool) → R) :
    applyAt target (mul b a) state = applyAt target b (applyAt target a state) := by
  funext i
  simp [applyAt, same_target, setBit_same, show setBit i target false target = false by simp [setBit],
    show setBit i target true target = true by simp [setBit]]

theorem applyAt_same_target_sequence (target : I) (gates : List (Matrix R)) (state : (I → Bool) → R) :
    applyAt target (sequenceMatrix gates) state =
      gates.foldl (fun s g => applyAt target g s) state := by
  induction gates generalizing state with
  | nil =>
    funext i
    simp only [sequenceMatrix, List.foldl_nil, applyAt, act, Semiring.one_mul, Semiring.zero_mul,
      AddCommMonoid.add_zero, AddCommMonoid.zero_add]
    have hbit : setBit i target (i target) = i := by
      funext q
      by_cases h : q = target <;> simp [setBit, h]
    cases h : i target <;> simp_all
  | cons g rest ih => rw [sequenceMatrix, applyAt_same_target, ih]; rfl

/-- info: 'Fusion.different_targets' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms different_targets

/-- info: 'Fusion.applyAt_same_target_sequence' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms applyAt_same_target_sequence

end ArbitraryWidth

-- GF-002: rows are (q0=0, q0=1) for each q1. Factor out 1/√2 once for H.
private def onQ0 (m v : Matrix Int) : Matrix Int := (act m v.1, act m v.2)

private def cnot01 (v : Matrix Int) : Matrix Int :=
  ((v.1.1, v.2.2), (v.2.1, v.1.2))

theorem cnot_boundary :
    let zero : Matrix Int := ((1, 0), (0, 0))
    let x := onQ0 ((0, 1), (1, 0))
    let h := onQ0 ((1, 1), (1, -1))
    h (cnot01 (x zero)) = ((0, 0), (1, -1)) ∧
    cnot01 (h (x zero)) = ((1, 0), (0, -1)) ∧
    h (x (cnot01 zero)) = ((1, -1), (0, 0)) := by decide

/-- info: 'Fusion.cnot_boundary' depends on axioms: [propext] -/
#guard_msgs in
#print axioms cnot_boundary

-- DG-003: encode each amplitude of |++⟩ as i^k/2. S and S† on q1
-- add +1 and -1 respectively to the exponents in the second row.
theorem diagonal_cnot_boundary :
    let plus : Matrix Int := ((0, 0), (0, 0))
    let phase := fun (d : Int) (v : Matrix Int) => (v.1, (v.2.1 + d, v.2.2 + d))
    phase (-1) (cnot01 (phase 1 plus)) = ((0, 1), (0, -1)) ∧
    cnot01 (phase (-1) (phase 1 plus)) = plus ∧
    phase (-1) (phase 1 (cnot01 plus)) = plus := by decide

/-- info: 'Fusion.diagonal_cnot_boundary' does not depend on any axioms -/
#guard_msgs in
#print axioms diagonal_cnot_boundary

-- QURI-RY-001: only RY(0) and RY(π), in units of π/4.
private def ry (units : Int) : Option (Matrix Int) :=
  match units with
  | 0 => some ((1, 0), (0, 1))
  | 4 => some ((0, -1), (1, 0))
  | _ => none

theorem shared_ry :
    let θ : Int := 2
    let φ : Int := 1
    let a := θ - 2 * φ
    let b := θ + 2 * φ
    (a, b) = (0, 4) ∧
    (do
      let m₀ ← ry a
      let m₁ ← ry b
      -- Left multiplication acts on q1, the row index.
      pure (mul m₁ (onQ0 m₀ ((1, 0), (0, 0))))) = some ((0, 0), (1, 0)) := by decide

/-- info: 'Fusion.shared_ry' depends on axioms: [propext] -/
#guard_msgs in
#print axioms shared_ry

end Fusion

namespace ControlledPhase

-- DG-001: |++⟩ with q0 controlling ±diag(3+4i, 4-3i)/5 on q1.
-- Amplitudes have denominator 10. Return Z weights ×100 and P(X₀=+) ×200.
def weights (s : Int) : List Int × Int :=
  let normSq := fun (x y : Int) => x * x + y * y
  let a := 3 * s
  let b := 4 * s
  ([normSq 5 0, normSq a b, normSq 5 0, normSq b (-a)],
   normSq (5 + a) b + normSq (5 + b) (-a))

theorem distinguish :
    weights 1 = ([25, 25, 25, 25], 170) ∧
    weights (-1) = ([25, 25, 25, 25], 30) := by decide

/-- info: 'ControlledPhase.distinguish' does not depend on any axioms -/
#guard_msgs in
#print axioms distinguish

end ControlledPhase

namespace Unitary

-- UM-002: column j goes to row (j + 1) mod dim with phase i^j.
private def cycleEntry (dim row col : Nat) : Int × Int :=
  if row = (col + 1) % dim then
    [(1, 0), (0, 1), (-1, 0), (0, -1)].getD (col % 4) (0, 0)
  else (0, 0)

-- With q1 set, H on the first target selects columns 0 and 1.
-- Add them in global basis order, omitting the common factor 1/√2.
private def output (size : Nat) (localRow : Nat → Nat)
    (m : Nat → Nat → Int × Int) : List (Int × Int) :=
  (List.range size).map fun k =>
    if k / 2 % 2 = 0 then (0, 0) else
      let row := localRow k
      let a := m row 0
      let b := m row 1
      (a.1 + b.1, a.2 + b.2)

theorem phase_and_position :
    let u := cycleEntry 4
    let out := output 8 fun k => k / 4 + 2 * (k % 2)
    let z : Int × Int := (0, 0)
    out u = [z, z, z, (0, 1), z, z, (1, 0), z] ∧
    out (fun r c => u c r) = [z, z, (1, 0), z, z, z, z, (0, -1)] ∧
    out (fun r c => ((u r c).1, -(u r c).2)) =
      [z, z, z, (0, -1), z, z, (1, 0), z] := by decide

-- Targets (3, 0, 2) in order of increasing local bit significance.
theorem variable_phase_and_position :
    let u := cycleEntry 8
    let out := output 16 fun k => k / 8 + 2 * (k % 2) + 4 * (k / 4 % 2)
    let z : Int × Int := (0, 0)
    out u = [z, z, z, (0, 1), z, z, z, z, z, z, (1, 0), z, z, z, z, z] ∧
    out (fun r c => u c r) = [z, z, (1, 0), z, z, z, z, z, z, z, z, z, z, z, z, (0, -1)] ∧
    out (fun r c => ((u r c).1, -(u r c).2)) =
      [z, z, z, (0, -1), z, z, z, z, z, z, (1, 0), z, z, z, z, z] := by decide

/-- info: 'Unitary.phase_and_position' depends on axioms: [propext] -/
#guard_msgs in
#print axioms phase_and_position

/-- info: 'Unitary.variable_phase_and_position' depends on axioms: [propext] -/
#guard_msgs in
#print axioms variable_phase_and_position

end Unitary
