import TrajectoryBits
import NativeTrajectory
import GpuDensityLayout
import Kraus
namespace GpuTrajectory
open Lean.Grind NativeTrajectory

private theorem bit_to_nat (value pos : Nat) :
    ((value >>> pos) &&& 1) = (value.testBit pos).toNat := by
  rw [Nat.shiftRight_eq_div_pow,Nat.and_one_is_mod,Nat.testBit_eq_decide_div_mod_eq]
  rcases Nat.mod_two_eq_zero_or_one (value / 2^pos) with h | h <;> simp [h]

theorem target_register (index column : Nat) (targets : List Nat) (unique : targets.Nodup) :
    input column targets (clear index targets) = NativeDensityCell.replaceBits index column targets := by
  let base := TrajectoryBits.clear index targets index
  have clearMath : clear index targets = base := by
    simp only [clear,base,TrajectoryBits.clear,bit_to_nat,Nat.shiftLeft_eq]
  rw [clearMath]
  have embed : input column targets base = TrajectoryBits.insert column targets 0 base := by
    simp only [input,TrajectoryBits.insert,bit_to_nat,Nat.shiftLeft_eq]
  rw [embed]
  have both := TrajectoryBits.clear_bits index targets index
  have cleared (q : Nat) (m : q ∈ targets) : base.testBit q = false := by
    simp only [base,both q unique (by simp),ite_eq_left m]
  apply Nat.eq_of_testBit_eq
  intro q
  by_cases m : q ∈ targets
  · obtain ⟨j,jh,eq⟩ := List.mem_iff_getElem.mp m
    subst q
    have h := TrajectoryBits.insert_selected column targets 0 base unique cleared ⟨j,jh⟩
    simp only [Nat.zero_add] at h
    exact h.trans (GpuDensityLayout.source_replace_selected index column targets unique ⟨j,jh⟩).symm
  · rw [TrajectoryBits.insert_other _ _ _ _ _ unique cleared m,
      GpuDensityLayout.source_replace_other _ _ _ _ m,
      both q unique (by simp),ite_eq_right m]

theorem addresses_fit (n index column : Nat) (targets : List Nat)
    (distinct : targets.Nodup) (valid : ∀ q ∈ targets, q < n)
    (ic : index < 2^n) (cc : column < 2^targets.length) :
    input column targets (clear index targets) < 2^n ∧
    row index targets * (2^targets.length) + column < (2^targets.length)*(2^targets.length) := by
  rw [target_register index column targets distinct]
  have r : row index targets < 2^targets.length :=
    GpuDensityLayout.source_pack_in_range _ _
  have a := Nat.mul_le_mul_right (2^targets.length) (show row index targets+1 ≤ 2^targets.length by omega)
  rw [Nat.add_mul,Nat.one_mul] at a
  exact ⟨GpuDensityLayout.source_replace_in_register _ _ _ _ valid ic,by omega⟩

private theorem machine {β R : Type} [Lean.Grind.CommSemiring R] (xs : List β)
    (terms : β → R × R) (initial : R)
    (re im : R → ℚ)
    (addRe : ∀ a b, re (a+b) = re a + re b) (addIm : ∀ a b, im (a+b) = im a + im b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b) :
    xs.foldl (fun a j => update (·+·) (·-·) (·*·) a
      (re (terms j).1,im (terms j).1) (re (terms j).2,im (terms j).2)) (re initial, im initial) =
    (re (initial + Kraus.total xs (fun j => (terms j).1 * (terms j).2)),
     im (initial + Kraus.total xs (fun j => (terms j).1 * (terms j).2))) := by
  induction xs generalizing initial with
  | nil => simp [Kraus.total,AddCommMonoid.add_zero]
  | cons i rest ih =>
    have updateOnce :
        update (·+·) (·-·) (·*·) (re initial,im initial)
          (re (terms i).1,im (terms i).1) (re (terms i).2,im (terms i).2) =
          (re (initial + (terms i).1 * (terms i).2),im (initial + (terms i).1 * (terms i).2)) := by
      simp only [update,mulRe,mulIm,addRe,addIm]
    rw [List.foldl_cons,updateOnce,ih]
    change (re ((initial + _) + _), im ((initial + _) + _)) =
      (re (initial + (_ + _)), im (initial + (_ + _)))
    rw [Semiring.add_assoc]
    rfl

theorem branch_action {R : Type} [Lean.Grind.CommSemiring R] (re im : R → ℚ)
    (zeroRe : re 0 = 0) (zeroIm : im 0 = 0)
    (addRe : ∀ a b, re (a+b) = re a + re b) (addIm : ∀ a b, im (a+b) = im a + im b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (n index : Nat) (targets : List Nat) (unique : targets.Nodup) (active : index < 2^n)
    (state matrix : Nat → R) :
    let dim := 2^targets.length
    let v := Kraus.act (List.range dim) (fun r c => matrix (r*dim+c))
      (fun c => state (NativeDensityCell.replaceBits index c targets))
      (NativeDensityCell.extractBits index targets)
    effect (2^n) dim index targets 0 (·+·) (·-·) (·*·)
      (fun i => (re (state i),im (state i))) (fun i => (re (matrix i),im (matrix i))) =
      some (index,(re v,im v)) := by
  simp only [effect,active,↓reduceIte,target_register _ _ _ unique]
  let d := 2^targets.length
  let t := fun c => (matrix (row index targets * d + c),
      state (NativeDensityCell.replaceBits index c targets))
  have contract := machine (List.range d) t 0 re im addRe addIm mulRe mulIm
  rw [zeroRe,zeroIm,AddCommMonoid.zero_add] at contract
  exact congrArg (fun v => some (index,v)) contract

theorem normalize_writes_selected (len index : Nat) (active : index < len) (scale : ℚ)
    (selected : Nat → ℚ × ℚ) :
    normalize len index (·*·) scale selected =
      some (index,((selected index).1*scale,(selected index).2*scale)) := by
  simp [normalize,active]

#print axioms target_register
#print axioms addresses_fit
#print axioms branch_action
end GpuTrajectory
