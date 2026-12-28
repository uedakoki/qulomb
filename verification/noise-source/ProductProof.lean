import Std
import Products
import FloatSourceLink

namespace NoiseProduct
open Lean.Grind
open MeasurementRoundoff (within)
variable {R : Type} [CommRing R]

def conj (a : R × R) : R × R := (a.1, -a.2)

def product (a b : R × R) : R × R :=
  (a.1 * b.1 - a.2 * b.2, a.1 * b.2 + a.2 * b.1)

theorem source32 (a b : R × R) :
    f32 (· + ·) (· - ·) (· * ·) a b = product a b := rfl

theorem source64 (a b : R × R) :
    f64 (· + ·) (· - ·) (· * ·) a b = product a b := rfl

theorem adjoint_terms (row operator : R × R) :
    f64 (· + ·) (· - ·) (· * ·) row (conj operator) =
      (row.1 * operator.1 + row.2 * operator.2,
        row.2 * operator.1 - row.1 * operator.2) := by
  rw [source64]
  apply Prod.ext <;> simp only [product,conj] <;> grind

theorem gram_terms (l r : R × R) :
    f64 (· + ·) (· - ·) (· * ·) (conj l) r =
      (l.1 * r.1 + l.2 * r.2, l.1 * r.2 - l.2 * r.1) := by
  rw [source64]
  apply Prod.ext <;> simp only [product,conj] <;> grind

-- Three local arithmetic errors, in common integer units. No independence,
-- relative accuracy near cancellation, or no-overflow conclusion is assumed.
theorem combine_add (x y p q e f g : Int)
    (h : within x p e) (i : within y q f) (v : Int)
    (j : within v (x+y) g) :
    within v (p+q) (e+f+g) := by
  unfold within at *
  omega

theorem source32_finite_error (a b : Int × Int) (add sub mul : Int → Int → Int)
    (p q r s : Int)
    (hp : within (mul a.1 b.1) (a.1*b.1) p)
    (hq : within (mul a.2 b.2) (a.2*b.2) q)
    (hr : within (mul a.1 b.2) (a.1*b.2) r)
    (hs : within (mul a.2 b.1) (a.2*b.1) s)
    (er ei : Int)
    (he : within (sub (mul a.1 b.1) (mul a.2 b.2)) (mul a.1 b.1 - mul a.2 b.2) er)
    (hi : within (add (mul a.1 b.2) (mul a.2 b.1)) (mul a.1 b.2 + mul a.2 b.1) ei) :
    within (f32 add sub mul a b).1 (product a b).1 (p+q+er) ∧
    within (f32 add sub mul a b).2 (product a b).2 (r+s+ei) :=
  ⟨FloatingCDF.advance hp hq he, combine_add _ _ _ _ _ _ _ hr hs _ hi⟩

omit [CommRing R] in
theorem same_rounded_product (a b : R × R) (add sub mul : R → R → R) :
    f64 add sub mul a b = f32 add sub mul a b := rfl


-- For Gram validation in f32 the finite coefficients are widened to f64
-- before multiplication. As in the f32 square proof, the 24-bit
-- significands and exponents [-149,104] need neither extra significand bits
-- nor a subnormal binary64 product. This is not true of arbitrary f64 inputs.
theorem widened_f32_product (a b : Nat) (ea eb : Int)
    (ha : a < 2^24) (hb : b < 2^24) (hea : -149 ≤ ea ∧ ea ≤ 104)
    (heb : -149 ≤ eb ∧ eb ≤ 104) :
    a*b < 2^53 ∧ -1022 ≤ ea+eb ∧ ea+eb ≤ 971 := by
  have h := Nat.mul_lt_mul_of_lt_of_lt ha hb
  dsimp at h
  omega

/-- info: 'NoiseProduct.widened_f32_product' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms widened_f32_product

-- Relate the native Gram component to the already verified compensated
-- accumulator. Coefficients here are those after the requested conversion.
-- The actual input-copy loop and the per-operation error budgets must
-- establish the supplied list and bound; we do not infer them from a tolerance.
theorem gram_accumulated_error (choose : Int × Int → Int)
    (pairs : List ((Int × Int) × (Int × Int)))
    (add sub mul : Int → Int → Int) (round : Int → Int)
    (terms : List Accumulation.Contribution)
    (correspond : terms.map (fun x => (x.exact,x.stored)) = pairs.map (fun (l,r) =>
      (choose (product (conj l) r), choose (f64 add sub mul (conj l) r))))
    (bound : Accumulation.traceBound round terms ⟨0,0⟩)
    (last : Int) (finish : let result := terms.foldl (Accumulation.sourceStep round) ⟨0,0⟩
      within (Accumulation.sourceFinish round result) (result.main + result.correction) last) :
    within (Accumulation.sourceFinish round (terms.foldl (Accumulation.sourceStep round) ⟨0,0⟩))
      (pairs.map (fun (l,r) => choose (product (conj l) r))).sum
      (Accumulation.errorTotal terms + last) := by
  have exactTerms := congrArg (fun xs : List (Int × Int) => (xs.map Prod.fst).sum) correspond
  simp only [List.map_map, Function.comp_def] at exactTerms
  have proof := Accumulation.generated_finish_error round terms bound last finish
  rw [← exactTerms]
  exact proof

/-- info: 'NoiseProduct.gram_accumulated_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms gram_accumulated_error

/-- info: 'NoiseProduct.source32' does not depend on any axioms -/
#guard_msgs in
#print axioms source32
/-- info: 'NoiseProduct.gram_terms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms gram_terms
/-- info: 'NoiseProduct.adjoint_terms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms adjoint_terms
/-- info: 'NoiseProduct.source32_finite_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms source32_finite_error
/-- info: 'NoiseProduct.same_rounded_product' does not depend on any axioms -/
#guard_msgs in
#print axioms same_rounded_product

end NoiseProduct
