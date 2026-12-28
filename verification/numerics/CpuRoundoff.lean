import Arithmetic
import NativeCpuKrausWeight

namespace Binary64
open NativeCpuKrausWeight

-- Every multiple of 2^-50 in [-8,8] is representable in binary64.
-- Compare only to these competitors, without assuming an error radius.
def spacing : ℚ := 1/2^50
def eps : ℚ := spacing/2
def Nearest (r : ℚ → ℚ) : Prop :=
  ∀ x : ℚ, |x| ≤ 4 → ∀ j : ℤ, |(j:ℚ)*spacing| ≤ 8 →
    |r x - x| ≤ |(j:ℚ)*spacing - x|

theorem error {r} (nearest : Nearest r) {x : ℚ} (range : |x| ≤ 4) :
    |r x - x| ≤ eps := by
  have pos : 0 < spacing := by norm_num [spacing]
  let j := (x/spacing).floor
  have lo : (j:ℚ)*spacing ≤ x := (le_div_iff₀ pos).mp (Rat.floor_le _)
  have hi : x < ((j+1:ℤ):ℚ)*spacing := (div_lt_iff₀ pos).mp (Rat.lt_floor_add_one _)
  have next : ((j+1:ℤ):ℚ)*spacing = (j:ℚ)*spacing + spacing := by push_cast; ring
  have small : spacing ≤ 1 := by norm_num [spacing]
  have bound := abs_le.mp range
  have a := nearest x range j (by rw [abs_le]; constructor <;> linarith)
  have b := nearest x range (j+1) (by rw [abs_le]; constructor <;> linarith)
  rw [abs_of_nonpos (sub_nonpos.mpr lo)] at a
  rw [abs_of_nonneg (sub_nonneg.mpr hi.le)] at b
  unfold eps
  linarith

def Binary32 (x : ℚ) : Prop :=
  ∃ (m : ℕ) (e : ℤ), m < 2^24 ∧ -149 ≤ e ∧ e ≤ 104 ∧ |x| = m * (2:ℚ)^e

-- This subset of binary64 suffices for every widened binary32 square.
def Exact64 (r : ℚ → ℚ) : Prop :=
  ∀ (m : ℕ) (e : ℤ), m < 2^53 → -1022 ≤ e → e ≤ 971 →
    r (m * (2:ℚ)^e) = m * (2:ℚ)^e

theorem square32 {r x} (exact64 : Exact64 r) (encoded : Binary32 x) :
    r (x*x) = x*x := by
  obtain ⟨m,e,hm,lo,hi,hx⟩ := encoded
  obtain ⟨size,lower,upper⟩ := DyadicEnvelope.f32_square_fits_binary64 m e hm ⟨lo,hi⟩
  have eq : x*x = ((m*m:ℕ):ℚ) * 2^(e+e) := by
    rw [← abs_of_nonneg (mul_self_nonneg x), abs_mul, hx, Rat.zpow_add (by norm_num)]
    push_cast
    ring
  rw [eq]
  exact exact64 _ _ size lower upper

theorem widened_leaf {r x y} (nearest : Nearest r) (exact64 : Exact64 r)
    (re : Binary32 x) (im : Binary32 y) (room : |x*x+y*y| ≤ 4) :
    |leaf32 (fun a b => r (a*b)) (fun a b => r (a+b)) id x y - (x*x+y*y)| ≤ eps := by
  simp only [leaf32,id,square32 exact64 re,square32 exact64 im]
  exact error nearest room

#print axioms widened_leaf
-- The two products may have opposite signs (general Pauli expectation).
theorem dot {r} (nearest : Nearest r) {u v : ℚ}
    (hx : |u| ≤ 1) (hy : |v| ≤ 1) :
    |r (r u + r v) - (u + v)| ≤ 3*eps := by
  have a := error nearest (x := u) (by linarith)
  have b := error nearest (x := v) (by linarith)
  have small : eps ≤ 1 := by norm_num [eps,spacing]
  rw [abs_le] at a b hx hy
  have c := error nearest (x := r (u)+r (v)) (by rw [abs_le]; constructor <;> linarith)
  rw [abs_le] at c
  rw [abs_le]
  constructor <;> linarith

/-- The same extracted f64 products and add are used after widening
    represented f32 inputs. The bound also allows non-grid amplitudes. -/
theorem cpu_leaf {r} (nearest : Nearest r) (single : Bool) {x y : ℚ}
    (hx : |x*x| ≤ 1) (hy : |y*y| ≤ 1) :
    let mul := fun a b => r (a*b)
    let add := fun a b => r (a+b)
    let z := if single then leaf32 mul add id x y else leaf64 mul add x y
    |z - (x*x+y*y)| ≤ 3*eps := by
  cases single <;> exact dot nearest hx hy

#print axioms dot
#print axioms error
#print axioms cpu_leaf
end Binary64
