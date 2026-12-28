import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Rat.BigOperators
import Mathlib.Tactic.Ring
open Finset
open scoped BigOperators
namespace ThermalPropagation

abbrev V (I : Type) := I → ℚ
abbrev M (I : Type) := I → I → ℚ

def step {I : Type} [Fintype I] (transfer : M I) (v : V I) : V I :=
  fun i => ∑ j, transfer i j * v j
def mass {I : Type} [Fintype I] (v : V I) := ∑ j, |v j|

theorem mass_triangle {I : Type} [Fintype I] (x y : V I) :
    mass (fun i => x i + y i) ≤ mass x + mass y := by
  unfold mass
  rw [← sum_add_distrib]
  exact sum_le_sum fun i _ => abs_add_le _ _

theorem stage_bound {I : Type} [Fintype I] (transfer : M I) (v : V I) (columnBound : ℚ)
    (column : ∀ j, ∑ i, |transfer i j| ≤ columnBound) :
    mass (step transfer v) ≤ columnBound * mass v := by
  calc
    _ ≤ ∑ i, ∑ j, |transfer i j| * |v j| := by
      apply sum_le_sum
      intro i _
      simpa only [step,abs_mul] using abs_sum_le_sum_abs (fun j => transfer i j*v j) univ
    _ = ∑ j, (∑ i, |transfer i j|) * |v j| := by
      rw [sum_comm]
      simp only [sum_mul]
    _ ≤ ∑ j, columnBound * |v j| :=
      sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (column j) (abs_nonneg _)
    _ = _ := (mul_sum _ _ _).symm

-- A composable representation or arithmetic residual. The source of each
-- bound is an independent obligation, not a floating-point assumption.
theorem one_step {I : Type} [Fintype I]
    (a b : M I) (x y residual : V I) (r ε d β δ : ℚ)
    (hr : 0 ≤ r) (he : 0 ≤ ε)
    (cols : ∀ j, ∑ i, |a i j| ≤ r)
    (diff : ∀ j, ∑ i, |a i j-b i j| ≤ ε)
    (input : mass (fun j => x j-y j) ≤ d)
    (ref : mass y ≤ β) (err : mass residual ≤ δ) :
    mass (fun i => step a x i + residual i-step b y i) ≤ r*d+ε*β+δ := by
  have expand : ∀ i, step a x i + residual i-step b y i =
      step a (fun j => x j-y j) i + step (fun i j => a i j-b i j) y i + residual i := by
    intro i
    simp only [step,mul_sub,sub_mul,sum_sub_distrib]
    ring
  let xv := step a (fun j => x j-y j)
  let yv := step (fun i j => a i j-b i j) y
  rw [show (fun i => step a x i + residual i-step b y i) =
      (fun i => (xv i+yv i)+residual i) by funext i; exact expand i]
  have left : mass xv ≤ r*d :=
    (stage_bound a _ r cols).trans (mul_le_mul_of_nonneg_left input hr)
  have right : mass yv ≤ ε*β :=
    (stage_bound _ y ε diff).trans (mul_le_mul_of_nonneg_left ref he)
  exact (mass_triangle (fun i => xv i+yv i) residual).trans
    (add_le_add ((mass_triangle xv yv).trans (add_le_add left right)) err)

def budget (r : ℚ) (localErr : Nat → ℚ) (initial : ℚ) : Nat → ℚ
  | 0 => initial
  | n+1 => r * budget r localErr initial n + localErr n

theorem repeated {I : Type} [Fintype I] (a b : M I)
    (x y residual : Nat → V I) (r ε d : ℚ) (β δ : Nat → ℚ)
    (hr : 0 ≤ r) (he : 0 ≤ ε)
    (cols : ∀ j, ∑ i, |a i j| ≤ r)
    (diff : ∀ j, ∑ i, |a i j-b i j| ≤ ε)
    (initial : mass (fun i => x 0 i-y 0 i) ≤ d)
    (ref : ∀ n, mass (y n) ≤ β n)
    (err : ∀ n, mass (residual n) ≤ δ n)
    (approx : ∀ n i, x (n+1) i = step a (x n) i + residual n i)
    (exact : ∀ n, y (n+1) = step b (y n)) :
    ∀ n, mass (fun i => x n i-y n i) ≤ budget r (fun k => ε*β k+δ k) d n := by
  intro n
  induction n with
  | zero => exact initial
  | succ n ih =>
    simp only [budget,approx,exact]
    rw [← add_assoc]
    exact one_step a b (x n) (y n) (residual n) r ε _ (β n) (δ n) hr he cols diff ih (ref _) (err _)

theorem observable_bound {I : Type} [Fintype I] (o : V I) (x y : V I) (β : ℚ)
    (position : ∀ j, |o j| ≤ 1) (diff : mass (fun i => x i-y i) ≤ β) :
    |(∑ j, o j*x j)-(∑ j, o j*y j)| ≤ β := by
  rw [← sum_sub_distrib]
  have bound : ∀ j, |o j*x j-o j*y j| ≤ |x j-y j| := by
    intro j
    rw [← mul_sub,abs_mul]
    simpa only [one_mul] using mul_le_mul_of_nonneg_right (position j) (abs_nonneg (x j-y j))
  exact (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun j _ => bound j).trans diff)

#print axioms repeated
#print axioms observable_bound
end ThermalPropagation
