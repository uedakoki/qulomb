import NativeTrajectory
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace TrajectoryNormalizationBound

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

abbrev Cell (F : Type) := F × F

def close (δ : F) (a b : Cell F) : Prop :=
  |a.1-b.1| ≤ δ ∧ |a.2-b.2| ≤ δ

-- pRoot and qRoot are independent positive roots of the exact selected
-- mass and the represented normalization denominator. Taking the specification
-- field to be the reals does not require either root to be rational.
theorem inverse_root_error {pRoot qRoot floor δ : F}
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (massError : |pRoot^2-qRoot^2| ≤ δ) :
    |1/pRoot-1/qRoot| ≤ δ/(2*floor^3) := by
  have ppos := positive.trans_le pFloor
  have qpos := positive.trans_le qFloor
  have both : 0 < pRoot+qRoot := add_pos ppos qpos
  have den : 0 < pRoot*qRoot*(pRoot+qRoot) := mul_pos (mul_pos ppos qpos) both
  have floorDen : 2*floor^3 ≤ pRoot*qRoot*(pRoot+qRoot) := by
    calc
      2*floor^3 = (floor*floor)*(floor+floor) := by ring
      _ ≤ pRoot*qRoot*(pRoot+qRoot) :=
        mul_le_mul (mul_le_mul pFloor qFloor positive.le ppos.le)
          (add_le_add pFloor qFloor) (add_nonneg positive.le positive.le) (mul_nonneg ppos.le qpos.le)
  have ratio : 1/pRoot-1/qRoot = (qRoot^2-pRoot^2)/(pRoot*qRoot*(pRoot+qRoot)) := by
    rw [div_sub_div 1 1 ppos.ne' qpos.ne', one_mul, mul_one,
      show qRoot^2-pRoot^2 = (qRoot-pRoot)*(pRoot+qRoot) by ring,
      mul_div_mul_right _ _ both.ne']
  rw [ratio, div_eq_mul_inv, abs_mul, abs_of_pos (inv_pos.mpr den), ← div_eq_mul_inv, abs_sub_comm]
  exact (div_le_div_of_nonneg_right massError den.le).trans
    (div_le_div_of_nonneg_left ((abs_nonneg _).trans massError)
      (mul_pos (by norm_num) (pow_pos positive _)) floorDen)

-- hostErr covers the actual sqrt, reciprocal and f64→f32 cast, not normalized
-- state error. The source proof must identify qRoot with the corresponding
-- Metal post-reapply read or CUDA's previously saved root, not with both.
theorem host_scale_error {pRoot qRoot floor scale δ hostErr : F}
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (massError : |pRoot^2-qRoot^2| ≤ δ) (host : |scale-1/qRoot| ≤ hostErr) :
    |scale-1/pRoot| ≤ hostErr+δ/(2*floor^3) ∧
      |scale| ≤ hostErr+1/floor := by
  constructor
  · rw [show scale-1/pRoot = (scale-1/qRoot)+(1/qRoot-1/pRoot) by ring]
    apply (abs_add_le ..).trans
    rw [abs_sub_comm (1/qRoot) (1/pRoot)]
    exact add_le_add host (inverse_root_error positive pFloor qFloor massError)
  · have qpos := positive.trans_le qFloor
    have inv : |1/qRoot| ≤ 1/floor := by
      rw [abs_of_pos (one_div_pos.mpr qpos)]
      exact div_le_div_of_nonneg_left zero_le_one positive qFloor
    rw [show scale = (scale-1/qRoot)+1/qRoot by ring]
    exact (abs_add_le ..).trans (add_le_add host inv)

private theorem scaled_component {ideal stored scale exactScale out actionErr scaleErr
    scaleBound magnitude mulErr : F}
    (cell : |stored-ideal| ≤ actionErr) (coeff : |scale-exactScale| ≤ scaleErr)
    (scaleFits : |scale| ≤ scaleBound) (idealFits : |ideal| ≤ magnitude)
    (multiply : |out-stored*scale| ≤ mulErr) :
    |out-ideal*exactScale| ≤ mulErr + scaleBound*actionErr + magnitude*scaleErr := by
  have stateChange : |scale*(stored-ideal)| ≤ scaleBound*actionErr := by
    rw [abs_mul]
    exact mul_le_mul scaleFits cell (abs_nonneg _) ((abs_nonneg _).trans scaleFits)
  have scaleChange : |ideal*(scale-exactScale)| ≤ magnitude*scaleErr := by
    rw [abs_mul]
    exact mul_le_mul idealFits coeff (abs_nonneg _) ((abs_nonneg _).trans idealFits)
  rw [show out-ideal*exactScale =
    ((out-stored*scale)+scale*(stored-ideal))+ideal*(scale-exactScale) by ring]
  exact (abs_add_le ..).trans
    (add_le_add ((abs_add_le ..).trans (add_le_add multiply stateChange)) scaleChange)

-- Bind the estimate to the freshly lowered normalizer's two actual stores.
-- The optional out-of-range lane returns none and has no update to certify.
theorem native_lane_error (len i : Nat) (active : i < len)
    (mul : F → F → F) (scratch : Nat → Cell F) (ideal : Cell F)
    {pRoot qRoot floor scale massErr hostErr actionErr mag mulErr : F}
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (mass : |pRoot^2-qRoot^2| ≤ massErr) (host : |scale-1/qRoot| ≤ hostErr)
    (action : close actionErr (scratch i) ideal)
    (fits : |ideal.1| ≤ mag ∧ |ideal.2| ≤ mag)
    (realMul : |mul (scratch i).1 scale-(scratch i).1*scale| ≤ mulErr)
    (imagMul : |mul (scratch i).2 scale-(scratch i).2*scale| ≤ mulErr) :
    ∃ out, NativeTrajectory.normalize len i mul scale scratch = some (i,out) ∧
      close (mulErr+(hostErr+1/floor)*actionErr+
        mag*(hostErr+massErr/(2*floor^3))) out (ideal.1*(1/pRoot),ideal.2*(1/pRoot)) := by
  obtain ⟨scaleNear,scaleLimit⟩ := host_scale_error positive pFloor qFloor mass host
  refine ⟨(mul (scratch i).1 scale,mul (scratch i).2 scale),
    by simp [NativeTrajectory.normalize,active], ?_, ?_⟩
  · exact scaled_component action.1 scaleNear scaleLimit fits.1 realMul
  · exact scaled_component action.2 scaleNear scaleLimit fits.2 imagMul

#print axioms inverse_root_error
#print axioms native_lane_error

end TrajectoryNormalizationBound
