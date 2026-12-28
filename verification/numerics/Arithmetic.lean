import GateRoundoff
import MidFloat

namespace SimulationError
open GateRoundoff

/-- An output flushed after rounding can lose at most one normal threshold.
    Input flushing must be charged before applying this lemma. -/
theorem flush {x y u tiny : ℚ} (err : |y-x| ≤ u) (pos : 0 ≤ tiny) :
    |(if |y| < tiny then 0 else y) - x| ≤ u + tiny := by
  split
  · have h := abs_add_le (y-x) (-y)
    rw [abs_neg, show y-x + -y = 0-x by ring] at h
    linarith
  · linarith

def outputFTZ (f : Format) (tiny : ℚ) (pos : 0 ≤ tiny) : Format where
  round x := (f.round x).map fun y => if |y| < tiny then 0 else y
  radius := f.radius
  quantum := f.quantum + tiny
  error_nonnegative := add_nonneg f.error_nonnegative pos
  round_checked := by
    intro x hx
    obtain ⟨y,hy,h⟩ := f.round_checked x hx
    exact ⟨_, by rw [hy]; rfl, flush h pos⟩

/-- Radius four leaves room for two unit squares and two prior
    roundings. Include a full least normal for optional output FTZ. -/
def allowance (precision emin : ℕ) : ℚ :=
  4 / 2^precision + 1 / 2^(emin+precision) + 1 / 2^emin

theorem binary_room (p emin : ℕ) (supported : (p = 24 ∧ emin = 126) ∨
    (p = 53 ∧ emin = 1022)) : 1+1 + 2*allowance p emin ≤ 4 := by
  rcases supported with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide +kernel

/-- Both actual evaluation orders for a squared complex magnitude. -/
def leaf (f : Format) (fused : Bool) (x y : ℚ) : Option ℚ := do
  let b ← f.round (y*y)
  if fused then f.round (x*x+b)
  else
    let a ← f.round (x*x)
    f.round (a+b)

theorem leaf_bound (f : Format) (fused : Bool) {x y k : ℚ}
    (real : |x*x| ≤ k) (imag : |y*y| ≤ k)
    (room : k+k + 2*f.quantum ≤ f.radius) :
    ∃ z, leaf f fused x y = some z ∧
      |z-(x*x+y*y)| ≤ (if fused then 2 else 3) * f.quantum := by
  have hk := (abs_nonneg _).trans real
  have hq := f.error_nonnegative
  obtain ⟨b,hb,vb⟩ := roundedProduct f imag (by linarith)
  cases fused
  · obtain ⟨a,ha,va⟩ := roundedProduct f real (by linarith)
    obtain ⟨z,hz,vz⟩ := roundedAdd va vb (by norm_num; linarith)
    exact ⟨z, by simp [leaf,hb,ha,hz], by simpa using vz.error⟩
  · obtain ⟨z,hz,vz⟩ := roundedFma real vb (by norm_num; linarith)
    exact ⟨z, by simp [leaf,hb,hz], by simpa using vz.error⟩

/-- An arbitrary reduction shape, with exact Born leaves independent
    of the evaluated leaves. Each internal node pays one local error. -/
inductive Reduction (round : ℚ → ℚ) (q : ℚ) : ℚ → ℚ → ℚ → Prop
  | atom {x y e} (bound : |y-x| ≤ e) : Reduction round q x y e
  | add {x y a b e g} (l : Reduction round q x a e) (r : Reduction round q y b g)
      (localAdd : |round (a+b)-(a+b)| ≤ q) :
      Reduction round q (x+y) (round (a+b)) (e+g+q)

theorem reduction_bound {round q x y e} (tree : Reduction round q x y e) :
    |y-x| ≤ e := by
  induction tree with
  | atom h => exact h
  | add _ _ h l r =>
    rw [abs_le] at *
    constructor <;> linarith

/-- A common positive unit turns a rational subtree bound into the
    integer sibling bound used by FiniteTree.Path.child. -/
theorem scaled_mass {round q e} {a l m : ℕ} {unit : ℚ} (pos : 0 < unit)
    (tree : Reduction round q (l*unit) (a*unit) e) (budget : e ≤ m*unit) :
    MidFloat.distance a l ≤ m := by
  have h := abs_le.mp (reduction_bound tree)
  have ha : (a:ℚ) ≤ l + (m:ℚ) := by
    apply le_of_mul_le_mul_right _ pos
    linarith
  have hl : (l:ℚ) ≤ a + (m:ℚ) := by
    apply le_of_mul_le_mul_right _ pos
    linarith
  have h₁ : a ≤ l + m := by exact_mod_cast ha
  have h₂ : l ≤ a + m := by exact_mod_cast hl
  unfold MidFloat.distance
  omega

theorem positive_total {round q x y e} (tree : Reduction round q x y e)
    (margin : e < x) : 0 < y := by
  have h := abs_le.mp (reduction_bound tree)
  linarith

/-- Convert the two integer inequalities from FiniteTree.key_frequency
    into a probability bound for a uniform tick. -/
theorem law_error {count width d s e : ℕ} (grid : 0 < d) (mass : 0 < s)
    (bounds : count*s < width + 2*e + s ∧ width < count*s + 2*e + s) :
    |(count : ℚ)/d - (width : ℚ)/(d*s)| ≤ (2*(e : ℚ)+s)/(d*s) := by
  have hd : (0:ℚ) < d := by exact_mod_cast grid
  have hs : (0:ℚ) < s := by exact_mod_cast mass
  have pos := mul_pos hd hs
  have upper : (count:ℚ)*s < width + 2*(e:ℚ) + s := by exact_mod_cast bounds.1
  have lower : (width:ℚ) < (count:ℚ)*s + 2*(e:ℚ) + s := by exact_mod_cast bounds.2
  apply le_of_mul_le_mul_right _ pos
  rw [← abs_of_pos pos, ← abs_mul, abs_of_pos pos, sub_mul, div_mul_cancel₀ _ pos.ne',
    div_mul_cancel₀ _ pos.ne', ← mul_assoc, div_mul_cancel₀ _ hd.ne', abs_le]
  constructor <;> linarith

#print axioms flush
#print axioms binary_room
#print axioms leaf_bound
#print axioms reduction_bound
#print axioms scaled_mass
#print axioms positive_total
#print axioms law_error
end SimulationError
