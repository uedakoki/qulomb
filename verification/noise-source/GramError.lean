import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Rat.BigOperators
import Mathlib.Tactic.Ring
open Finset
open scoped BigOperators
namespace NoiseGramError

theorem quadratic_entrywise_budget {ι : Type} (s : Finset ι)
    (term : ι → ι → ℚ) (amplitude : ι → ℚ) (ε : ℚ) (hε : 0 ≤ ε)
    (entry : ∀ i ∈ s, ∀ j ∈ s, |term i j| ≤ ε * (amplitude i * amplitude j)) :
    |∑ i ∈ s, ∑ j ∈ s, term i j| ≤ ε * s.card * ∑ i ∈ s, amplitude i ^ 2 := by
  have pair (i j : ι) (hi : i ∈ s) (hj : j ∈ s) :
      |term i j| ≤ ε * ((amplitude i ^ 2 + amplitude j ^ 2) / 2) := by
    refine (entry i hi j hj).trans (mul_le_mul_of_nonneg_left ?_ hε)
    apply (le_div_iff₀ (by decide : (0:ℚ) < 2)).mpr
    apply le_of_sub_nonneg
    convert sq_nonneg (amplitude i - amplitude j) using 1; ring
  calc
    _ ≤ ∑ i ∈ s, ∑ j ∈ s, |term i j| := by
      apply (abs_sum_le_sum_abs _ _).trans
      exact sum_le_sum fun i _ => abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, ∑ j ∈ s, ε * ((amplitude i ^ 2 + amplitude j ^ 2) / 2) :=
      sum_le_sum fun i hi => sum_le_sum fun j hj => pair i j hi hj
    _ = _ := by
      simp only [div_eq_mul_inv,mul_add,← mul_sum,add_mul,sum_add_distrib,sum_const,nsmul_eq_mul,← sum_mul]
      ring

-- Re(G[i,j] * conj(ψ[i]) * ψ[j]), using the checked K†K orientation.
def errorTerm (a b x y u v : ℚ) : ℚ := a*x*u + a*y*v + b*y*u - b*x*v

private theorem abs_sum4 (p q r s : ℚ) : |p+q+r-s| ≤ |p|+|q|+|r|+|s| := by
  have h1 : |(p + q + r) - s| ≤ |p + q + r| + |s| := abs_sub (p + q + r) s
  have h2 : |p + q + r| ≤ |p + q| + |r| := abs_add_le (p + q) r
  have h3 : |p + q| ≤ |p| + |q| := abs_add_le p q
  have h4 : |p + q + r| + |s| ≤ (|p + q| + |r|) + |s| := add_le_add h2 le_rfl
  have h5 : (|p + q| + |r|) + |s| ≤ (|p| + |q| + |r|) + |s| :=
    add_le_add (add_le_add h3 le_rfl) le_rfl
  exact le_trans h1 (le_trans h4 h5)

private theorem abs_errorTerm (ε a b x y u v : ℚ) (ha : |a| ≤ ε) (hb : |b| ≤ ε) :
    |errorTerm a b x y u v| ≤ ε * ((|x| + |y|) * (|u| + |v|)) := by
  have three (c i j : ℚ) (hc : |c| ≤ ε) : |c*i*j| ≤ ε * |i| * |j| := by
    rw [abs_mul,abs_mul]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hc (abs_nonneg i)) (abs_nonneg j)
  calc
    _ ≤ |a*x*u| + |a*y*v| + |b*y*u| + |b*x*v| := abs_sum4 (a*x*u) (a*y*v) (b*y*u) (b*x*v)
    _ ≤ ((ε*|x| *|u| + ε*|y| *|v|) + ε*|y| *|u|) + ε*|x| *|v| :=
      add_le_add (add_le_add (add_le_add (three a x u ha) (three a y v ha))
        (three b y u hb)) (three b x v hb)
    _ = _ := by ring

theorem complex_entry_trace_budget {ι : Type} (s : Finset ι) (a b : ι → ι → ℚ)
    (x y : ι → ℚ) (ε : ℚ) (hε : 0 ≤ ε)
    (entry : ∀ i ∈ s, ∀ j ∈ s, |a i j| ≤ ε ∧ |b i j| ≤ ε) :
    |∑ i ∈ s, ∑ j ∈ s, errorTerm (a i j) (b i j) (x i) (y i) (x j) (y j)|
      ≤ 2*ε*s.card * ∑ i ∈ s, (x i ^ 2 + y i ^ 2) := by
  have scaled (i : ι) : (|x i| + |y i|) ^ 2 ≤ 2*(x i ^ 2 + y i ^ 2) := by
    apply le_of_sub_nonneg
    rw [← sq_abs (x i),← sq_abs (y i)]
    convert sq_nonneg (|x i| - |y i|) using 1
    ring
  calc
    _ ≤ ε * s.card * ∑ i ∈ s, (|x i| + |y i|) ^ 2 :=
      quadratic_entrywise_budget s (fun i j => errorTerm (a i j) (b i j) (x i) (y i) (x j) (y j))
        (fun i => |x i| + |y i|) ε hε
        (fun i hi j hj => abs_errorTerm ε _ _ _ _ _ _ (entry i hi j hj).1 (entry i hi j hj).2)
    _ ≤ ε * s.card * ∑ i ∈ s, 2*(x i ^ 2 + y i ^ 2) :=
      mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => scaled i) (mul_nonneg hε (Nat.cast_nonneg _))
    _ = _ := by rw [← mul_sum]; ring

-- Exact reachable densities are nonnegative weighted sums of pure states.
-- This avoids a spectral theorem and a new large library dependency.
theorem reachable_trace_budget {ι P : Type} (basis : Finset ι) (paths : Finset P)
    (a b : ι → ι → ℚ) (x y : P → ι → ℚ) (w : P → ℚ) (ε : ℚ) (hε : 0 ≤ ε)
    (entry : ∀ i ∈ basis, ∀ j ∈ basis, |a i j| ≤ ε ∧ |b i j| ≤ ε)
    (positive : ∀ p ∈ paths, 0 ≤ w p) :
    |∑ p ∈ paths, w p *
      (∑ i ∈ basis, ∑ j ∈ basis, errorTerm (a i j) (b i j) (x p i) (y p i) (x p j) (y p j))|
      ≤ (2 * ε * basis.card) * ∑ p ∈ paths, w p * ∑ i ∈ basis, (x p i ^ 2 + y p i ^ 2) := by
  rw [mul_sum]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro p hp
  rw [abs_mul,abs_of_nonneg (positive p hp),← mul_assoc,mul_comm (2 * ε * basis.card),mul_assoc]
  exact mul_le_mul_of_nonneg_left
    (complex_entry_trace_budget basis a b (x p) (y p) ε hε entry) (positive p hp)

/-- info: 'NoiseGramError.reachable_trace_budget' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reachable_trace_budget
end NoiseGramError
