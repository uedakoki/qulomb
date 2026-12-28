import NativeCpuKrausWeight
import NativeCpuTrajectory
import FloatSourceLink
import Mathlib.Algebra.BigOperators.Group.List.Basic

namespace CpuGrid
open Accumulation NativeCpuKrausWeight NativeCpuTrajectory

-- Magnitudes are in units of 2^-26. Products, totals and residuals are
-- in units of 2^-53. Both signs of every integer through 2^53 fit f64.
def Nearest (r : Int → Int) : Prop :=
  ∀ x z : Int, x.natAbs ≤ 2^53 → z.natAbs ≤ 2^53 → (r x - x).natAbs ≤ (z - x).natAbs

theorem keep {r} (rn : Nearest r) {x : Int} (small : x.natAbs ≤ 2^53) : r x = x := by
  have := rn x x small small
  omega

def squareSum (p : Nat × Nat) := 2*p.1*p.1 + 2*p.2*p.2

def stored (single : Bool) (r : Int → Int) (p : Nat × Nat) :=
  let mul := fun x y : Int => r (2*x*y)
  let add := fun x y : Int => r (x+y)
  if single then leaf32 mul add Int.ofNat p.1 p.2
  else leaf64 mul add (Int.ofNat p.1) (Int.ofNat p.2)

theorem leaf_exact (single : Bool) {r} (rn : Nearest r) (p : Nat × Nat)
    (fit : squareSum p ≤ 2^53) : stored single r p = ↑(squareSum p) := by
  unfold squareSum at *
  have a := keep rn (x := ↑(2*p.1*p.1)) (by omega)
  have b := keep rn (x := ↑(2*p.2*p.2)) (by omega)
  have c := keep rn (x := ↑(2*p.1*p.1 + 2*p.2*p.2)) (by omega)
  simp at a b c
  cases single <;> simp [stored, leaf32, leaf64, a, b, c]

def term (w : Nat) : Contribution := ⟨w,w,0,0,0,0⟩

theorem fold_exact {r} (rn : Nearest r) (ws : List Nat) (start : Nat)
    (fit : start + ws.sum ≤ 2^53) :
    (ws.map term).foldl (sourceStep r) ⟨start,0⟩ = ⟨↑(start+ws.sum),0⟩ := by
  induction ws generalizing start with
  | nil => simp
  | cons w ws ih =>
    simp only [List.sum_cons] at fit
    have stepEq : sourceStep r ⟨start,0⟩ (term w) = ⟨↑(start+w),0⟩ := by
      have add := keep rn (x := (start:Int)+w) (by omega)
      have left := keep rn (x := (start:Int)-(start+w)) (by omega)
      have right := keep rn (x := (w:Int)-(start+w)) (by omega)
      have zero := keep rn (x := 0) (by decide)
      rw [sourceStep_eq]
      simp only [step, operands, term, add, Int.natCast_add]
      have l : (start:Int)-(start+w)+w = 0 := by omega
      have g : (w:Int)-(start+w)+start = 0 := by omega
      by_cases h : (start:Int).natAbs ≥ (w:Int).natAbs <;>
        simp only [h, ↓reduceIte, left, right, Int.zero_add, l, g, zero]
    rw [List.map_cons, List.foldl_cons, stepEq, ih (start+w) (by omega)]
    simp [Nat.add_assoc]

theorem total_exact {r} (rn : Nearest r) (ws : List Nat) (fit : ws.sum ≤ 2^53) :
    reduce r (ws.map term) = ↑ws.sum := by
  unfold reduce
  have h := fold_exact rn ws 0 (by omega)
  simp at h
  rw [h]
  simpa [sourceFinish] using keep rn (x := ↑ws.sum) (by omega)

/-- Convert the represented two-plane inputs used by both typed paths.
    An input permutation only changes the order of these codes. -/
def weights (single : Bool) (r : Int → Int) (v : List (Nat × Nat)) :=
  v.map fun p => (stored single r p).toNat

theorem planes (single : Bool) {r} (rn : Nearest r) (v : List (Nat × Nat))
    (fit : (v.map squareSum).sum ≤ 2^53) :
    weights single r v = v.map squareSum := by
  induction v with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons] at fit
    rw [weights, List.map_cons, leaf_exact single rn p (by omega), Int.toNat_natCast,
      List.map_cons, ← ih (by omega)]
    rfl

theorem permutation (single : Bool) {r} (rn : Nearest r) {v w : List (Nat × Nat)}
    (same : v.Perm w) (fit : (v.map squareSum).sum ≤ 2^53) :
    reduce r ((weights single r w).map term) = ↑(v.map squareSum).sum := by
  have eq := (same.map squareSum).sum_eq
  rw [planes single rn w (by omega), total_exact rn _ (by omega), eq]

def subtract (r : Int → Int) (t w : Nat) := (r ((t:Int)-w)).toNat

theorem scan {r} (rn : Nearest r) (ws : List Nat) (q : Nat)
    (inside : q < ws.sum) (fit : ws.sum ≤ 2^53) :
    first (subtract r) (fun w => decide (0 < w)) (fun a b => decide (a < b))
      (fun a b => decide (a ≤ b)) q ws = some (CDF.select ws q) := by
  induction ws generalizing q with
  | nil => simp at inside
  | cons w ws ih =>
    simp only [List.sum_cons] at inside fit
    by_cases h : q < w
    · simp [first, CDF.select, h, show 0 < w by omega]
    · have diff : subtract r q w = q-w := by
        unfold subtract
        rw [keep rn (by omega)]
        omega
      simp [first, CDF.select, h, diff, ih (q-w) (by omega) (by omega)]

-- For a normalized grid the product (q/D)*1 has integer code q.
-- Keep the primitive product open away from this exact input.
theorem terminal_key {r} (rn : Nearest r) (ws : List Nat) (q : Nat)
    (unit : ws.sum = 2^53) (range : q < 2^53) (length : ws.length ≤ 2^64)
    (mul : Nat → Nat → Nat) (unitProduct : mul q (2^53) = (r q).toNat) :
    terminal (fun _ => true) (fun _ => true) (fun w => decide (0 < w))
      mul (subtract r) (fun a b => decide (a < b)) (fun a b => decide (a ≤ b))
      (fun xs => (reduce r (xs.map term)).toNat) 0 1 2 3 q ws =
      .ok (CDF.select ws q) := by
  have inside : q < ws.sum := by omega
  have index := (CDF.in_range ws q).2 inside
  have finite : ws.any (fun _ => false) = false := by simp
  simp only [terminal, Bool.not_true, Bool.false_or, finite, Bool.false_eq_true, ↓reduceIte,
    total_exact rn ws (by omega), Int.toNat_natCast, unit, unitProduct,
    keep rn (x := ↑q) (by omega), scan rn ws q inside (by omega)]
  simp [resolve, key]; omega

theorem zero_root {r} (rn : Nearest r) (ws : List Nat) (zero : ws.sum = 0)
    (draw : Nat) (mul : Nat → Nat → Nat) :
    terminal (fun _ => true) (fun _ => true) (fun w => decide (0 < w))
      mul (subtract r) (fun a b => decide (a < b)) (fun a b => decide (a ≤ b))
      (fun xs => (reduce r (xs.map term)).toNat) 0 1 2 3 draw ws = .error 1 := by
  simp [terminal, total_exact rn ws (by omega), zero]

-- Both entries of H|0> are 11863283 / 2^24 after narrowing to f32.
-- The exact accumulator applies, but the unit-mass CDF theorem cannot.
theorem hadamard_mass {r} (rn : Nearest r) :
    let v := [(11863283 * 4, 0), (11863283 * 4, 0)]
    let ws := weights true r v
    reduce r (ws.map term) = 9007198946437696 ∧ (v.map squareSum).sum < 2^53 := by
  intro v ws
  have fit : (v.map squareSum).sum < 2^53 := by decide
  unfold ws
  rw [planes true rn v (Nat.le_of_lt fit), total_exact rn _ (Nat.le_of_lt fit)]
  exact ⟨by decide, fit⟩

#print axioms hadamard_mass
#print axioms zero_root
#print axioms leaf_exact
#print axioms total_exact
#print axioms permutation
#print axioms terminal_key
end CpuGrid
