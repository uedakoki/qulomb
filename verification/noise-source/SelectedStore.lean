import FloatSourceLink
import SelectedScale

namespace SelectedStore

open Accumulation
open SelectedScale (Positive64 Nearest64)
local notation "P₂" => SelectedScale.p2
local notation "u₆₄" => P₂ (-53)
local notation "u₃₂" => P₂ (-24)
local notation "t₆₄" => P₂ (-1075)
local notation "t₃₂" => P₂ (-150)

private theorem nonnegative_sum (rows : List Contribution)
    (h : ∀ c ∈ rows, 0 ≤ c.stored) : 0 ≤ (rows.map Contribution.stored).sum := by
  induction rows with
  | nil => simp
  | cons v vs ih =>
    have hv := h v (by simp)
    have hvs := ih (fun x hx => h x (List.mem_cons_of_mem v hx))
    simpa only [List.map_cons, List.sum_cons] using add_nonneg hv hvs

/-- Nonnegative represented rows in their native visit order, not ideal Kraus masses. -/
theorem rows_below_returned (round : Int → Int) (rows : List Contribution) (last : Int)
    (same : ∀ c ∈ rows, c.exact = c.stored) (nonneg : ∀ c ∈ rows, 0 ≤ c.stored)
    (trace : traceBound round rows ⟨0, 0⟩)
    (finish : let out := rows.foldl (sourceStep round) ⟨0, 0⟩
      MeasurementRoundoff.within (sourceFinish round out) (out.main + out.correction) last)
    (small : 2 * (errorTotal rows + last) ≤ exactTotal rows) :
    let p := sourceFinish round (rows.foldl (sourceStep round) ⟨0, 0⟩)
    exactTotal rows = (rows.map Contribution.stored).sum ∧
      exactTotal rows ≤ 2 * p ∧
      ∀ c ∈ rows, c.stored ≤ 2 * p := by
  have eq : exactTotal rows = (rows.map Contribution.stored).sum := by
    unfold exactTotal
    congr 1
    apply List.map_congr_left
    exact same
  have bound := generated_finish_error round rows trace last finish
  unfold MeasurementRoundoff.within at bound
  have total : exactTotal rows ≤
      2 * sourceFinish round (rows.foldl (sourceStep round) ⟨0, 0⟩) := by omega
  refine ⟨eq, total, ?_⟩
  intro c mem
  apply le_trans _ total
  rw [eq]
  clear trace finish small total bound eq same
  induction rows with
  | nil => simp at mem
  | cons first rest ih =>
    have restNonneg : ∀ v ∈ rest, 0 ≤ v.stored :=
      fun v hv => nonneg v (List.mem_cons_of_mem first hv)
    have firstNonneg := nonneg first (by simp)
    simp only [List.mem_cons] at mem
    simp only [List.map_cons, List.sum_cons]
    rcases mem with rfl | mem
    · have hr := nonnegative_sum rest restNonneg
      omega
    · have h := ih restNonneg mem
      omega

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

/-- Decode the reducer and a member row in the same positive dyadic unit. -/
theorem decode_below_twice {unit : F} {row p : Int} (unitPos : 0 < unit)
    (bound : row ≤ 2 * p) : unit * (row : F) ≤ 2 * (unit * (p : F)) := by
  have hc : (row : F) ≤ 2 * (p : F) := by exact_mod_cast bound
  calc
    unit * (row : F) ≤ unit * (2 * (p : F)) := mul_le_mul_of_nonneg_left hc unitPos.le
    _ = 2 * (unit * (p : F)) := by ring

/-- The row sum cannot be lower than one of two nonnegative represented addends:
    rounding to a result below that addend would be worse than that candidate. -/
theorem rounded_row_above_square {square other row : F} (otherNonnegative : 0 ≤ other)
    (nearest : |row-(square+other)| ≤ |square-(square+other)|) : square ≤ row := by
  have rhs : |square-(square+other)| = other := by
    rw [show square-(square+other) = -other by ring, abs_neg, abs_of_nonneg otherNonnegative]
  rw [rhs] at nearest
  have h := (abs_le.mp nearest).1
  linarith

/-- A local f64 square bound plus monotone nonnegative rounded row addition.
    For widened f32 the local square error can instead be discharged by exact widening. -/
theorem squared_lane_below {x square row p : F}
    (pRepr : Positive64 p) (squareInRow : square ≤ row) (rowInTotal : row ≤ 2*p)
    (squareError : |square-x^2| ≤ u₆₄*x^2+t₆₄) : x^2 ≤ 4*p := by
  have half : (2 : F) * t₆₄ = P₂ (-1074) := by
    unfold SelectedScale.p2
    rw [show (-1074 : ℤ) = 1 + -1075 by decide,
      zpow_add₀ (by norm_num : (2:F) ≠ 0), zpow_one]
  have tiny : (2 : F)*t₆₄ ≤ p := (le_of_eq half).trans (SelectedScale.represented_bounds pRepr).1
  have small : u₆₄ ≤ (1 : F)/4 := by norm_num [SelectedScale.p2]
  have sq4 : u₆₄*x^2 ≤ (1 : F)/4*x^2 := mul_le_mul_of_nonneg_right small (sq_nonneg x)
  have hlo := (abs_le.mp squareError).1
  have pNonneg : 0 ≤ p :=
    (zpow_pos (by norm_num : (0:F)<2) _).le.trans (SelectedScale.represented_bounds pRepr).1
  linarith only [hlo, tiny, sq4, squareInRow, rowInTotal, pNonneg]

/-- The scalar audit's actual root-then-reciprocal model makes lane headroom a
    conclusion, not an extra premise. It does not imply a normal output. -/
theorem scaled_lane_bounded {x p q r s : F}
    (pRepr : Positive64 p) (qNonneg : 0 ≤ q) (qSquared : q^2=p)
    (root : Nearest64 q r) (recip : Nearest64 (1/r) s)
    (squareBound : x^2 ≤ 4*p) :
    |x*s| ≤ 3 := by
  have pPos : 0 < p :=
    (zpow_pos (by norm_num : (0:F)<2) _).trans_le (SelectedScale.represented_bounds pRepr).1
  have qPos : 0 < q := by
    by_contra! h
    have hz : q = 0 := le_antisymm h qNonneg
    simp [hz] at qSquared
    linarith
  have hs := SelectedScale.normalized_scale pRepr qNonneg qSquared root recip
  have spos : 0 < s := (zpow_pos (by norm_num : (0:F)<2) _).trans_le hs.2.2.1
  have eta : 2*SelectedScale.unitRoundoff/(1-SelectedScale.unitRoundoff) ≤ (1 : F)/2 := by
    norm_num [SelectedScale.unitRoundoff, SelectedScale.p2]
  have upper := (abs_le.mp hs.2.2.2.2).2.trans (div_le_div_of_nonneg_right eta qPos.le)
  change s - 1/q ≤ (1/2)/q at upper
  have sqAbs : |x|^2 ≤ (2*q)^2 := by
    rw [sq_abs]
    nlinarith only [qSquared, squareBound]
  have abr : |x| ≤ 2*q := by
    by_contra! bad
    have lower := mul_pos (sub_pos.mpr bad)
      (add_pos_of_nonneg_of_pos (abs_nonneg x) (by positivity : 0 < 2*q))
    nlinarith only [lower,sqAbs]
  have sBound : s ≤ (3/2)/q := by
    calc
      s ≤ 1/q+(1/2)/q := by linarith
      _ = (3/2)/q := by rw [← add_div]; norm_num
  calc
    |x*s| = |x| * s := by rw [abs_mul, abs_of_pos spos]
    _ ≤ (2*q)*s := mul_le_mul_of_nonneg_right abr spos.le
    _ ≤ (2*q)*((3/2)/q) := mul_le_mul_of_nonneg_left sBound (by positivity)
    _ = 2 * (((3/2)/q)*q) := by ring
    _ = 3 := by rw [div_mul_cancel₀ _ qPos.ne']; norm_num

def mulError : F := 3*u₆₄+t₆₄
def castError : F := mulError + u₃₂*(3+mulError)+t₃₂

/-- The binary64 result is certified without a binary32 premise. -/
theorem rounded_wide_lane {z mul64 : F}
    (bounded : |z| ≤ 3)
    (multiply : |mul64-z| ≤ u₆₄*|z|+t₆₄) :
    |mul64-z| ≤ mulError ∧ |mul64| ≤ 3+mulError ∧ |mul64| ≤ 4 := by
  have u64 : (0 : F) ≤ u₆₄ := (zpow_pos (by norm_num : (0:F)<2) _).le
  have me : |mul64-z| ≤ mulError := by
    unfold mulError
    linarith only [multiply, mul_le_mul_of_nonneg_left bounded u64]
  have mu : |mul64| ≤ 3 + mulError := by
    have triangle := abs_add_le (mul64-z) z
    rw [sub_add_cancel] at triangle
    linarith only [triangle, me, bounded]
  have half : (t₆₄ : F) ≤ 1/2 := by
    calc
      t₆₄ ≤ P₂ (-1) := zpow_right_mono₀ (by norm_num : (1:F) ≤ 2) (by norm_num)
      _ = 1/2 := by norm_num [SelectedScale.p2]
  have small : (u₆₄ : F) ≤ 1/8 := by norm_num [SelectedScale.p2]
  have room : (mulError : F) ≤ 1 := by
    unfold mulError
    linarith only [small,half]
  exact ⟨me,mu,by linarith only [mu,room]⟩

/-- Two separate local rounding premises, not the final two-round error. -/
theorem rounded_cast_lane {z mul64 cast32 : F}
    (wideError : |mul64-z| ≤ mulError) (wideMagnitude : |mul64| ≤ 3+mulError)
    (cast : |cast32-mul64| ≤ u₃₂*|mul64|+t₃₂) : |cast32-z| ≤ castError := by
  have u32 : (0 : F) ≤ u₃₂ := (zpow_pos (by norm_num : (0:F)<2) _).le
  have triangle := abs_add_le (cast32-mul64) (mul64-z)
  rw [sub_add_sub_cancel] at triangle
  unfold castError
  linarith only [triangle,wideError,cast,mul_le_mul_of_nonneg_left wideMagnitude u32]

/-- Joined lane for the very same represented row and reducer payload.
    The partial primitive calls expose finite success independently of the final error. -/
theorem selected_reducer_to_store {round : Int → Int} {rows : List Contribution} {last : Int}
    (same : ∀ c ∈ rows, c.exact = c.stored) (nonneg : ∀ c ∈ rows, 0 ≤ c.stored)
    (trace : traceBound round rows ⟨0, 0⟩)
    (finish : let out := rows.foldl (sourceStep round) ⟨0, 0⟩
      MeasurementRoundoff.within (sourceFinish round out) (out.main + out.correction) last)
    (small : 2 * (errorTotal rows + last) ≤ exactTotal rows)
    {c : Contribution} (sameRow : c ∈ rows) {unit x square other q r s : F} (unitPos : 0 < unit)
    (otherNonnegative : 0 ≤ other)
    (rowNearest : |unit*(c.stored : F)-(square+other)| ≤ |square-(square+other)|)
    (squareError : |square-x^2| ≤ u₆₄*x^2+t₆₄)
    (mass : let p := unit*(sourceFinish round (rows.foldl (sourceStep round) ⟨0, 0⟩) : F)
      Positive64 p ∧ q^2 = p)
    (qNonneg : 0 ≤ q) (root : Nearest64 q r) (recip : Nearest64 (1/r) s)
    (mul64 : F → Option F)
    (wide : ∀ z, |z| ≤ 3 → ∃ w, mul64 z = some w ∧ |w-z| ≤ u₆₄*|z|+t₆₄) :
    ∃ w, mul64 (x*s) = some w ∧ |w-x*s| ≤ mulError ∧ |w| ≤ 4 ∧
      ∀ cast32 : F → Option F,
          (|w| ≤ 4 → ∃ v, cast32 w = some v ∧ |v-w| ≤ u₃₂*|w|+t₃₂) →
          ∃ v, cast32 w = some v ∧ |v-x*s| ≤ castError := by
  obtain ⟨pb, qb⟩ := mass
  have rowBound := (rows_below_returned round rows last same nonneg trace finish small).2.2 c sameRow
  have bound := squared_lane_below pb (rounded_row_above_square otherNonnegative rowNearest)
    (decode_below_twice unitPos rowBound) squareError
  have fits := scaled_lane_bounded pb qNonneg qb root recip bound
  obtain ⟨w,wStore,wError⟩ := wide (x*s) fits
  obtain ⟨wNear,wMagnitude,wFits⟩ := rounded_wide_lane fits wError
  refine ⟨w,wStore,wNear,wFits,?_⟩
  intro cast32 narrow
  obtain ⟨v,vStore,vError⟩ := narrow wFits
  exact ⟨v,vStore,rounded_cast_lane wNear wMagnitude vError⟩

#print axioms rows_below_returned
#print axioms squared_lane_below
#print axioms scaled_lane_bounded
#print axioms rounded_wide_lane
#print axioms rounded_cast_lane
#print axioms selected_reducer_to_store
end SelectedStore
