import MachineReindex
import FloatSourceLink
import NativeCpuKrausWeight
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Algebra.BigOperators.Ring.List

/-! From the checked CPU Kraus leaf visit to the represented branch norm.
The mathematical coordinate split precedes the source link; only exact sums may be reordered. -/

namespace CpuKrausPilot

open scoped BigOperators

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

theorem roots_from_mass_margin {ideal rounded p q budget floor : F}
    (idealRoot : p^2 = ideal) (roundedRoot : q^2 = rounded)
    (pNonneg : 0 ≤ p) (qNonneg : 0 ≤ q)
    (positive : 0 < floor) (round : |rounded - ideal| ≤ budget)
    (margin : floor^2 + budget ≤ ideal) :
    floor ≤ p ∧ floor ≤ q ∧ 0 < rounded := by
  have gap : -budget ≤ rounded - ideal := (abs_le.mp round).1
  have room : floor^2 ≤ rounded := by linarith
  have budgetNonneg := (abs_nonneg _).trans round
  have idealRoom : floor^2 ≤ ideal := by linarith
  have rootBound (a : F) (ha : 0 ≤ a) (fits : floor^2 ≤ a^2) : floor ≤ a := by
    by_contra! h
    have pp : 0 < floor+a := add_pos_of_pos_of_nonneg positive ha
    have aa : 0 < (floor-a)*(floor+a) := mul_pos (sub_pos.mpr h) pp
    nlinarith
  rw [← idealRoot] at idealRoom
  refine ⟨rootBound p pNonneg idealRoom, rootBound q qNonneg (roundedRoot ▸ room), ?_⟩
  exact (pow_pos positive 2).trans_le room

-- The written binary64 scale is a rounded reciprocal of the rounded sqrt.
-- The bound does *not* assume that either operation alone returns 1/q.
theorem host_error_from_two_rounds {q root scale floor sqrtError reciprocalError : F}
    (positive : 0 < floor) (qFloor : floor ≤ q)
    (rootNear : |root-q| ≤ sqrtError) (rootRoom : sqrtError ≤ floor/2)
    (reciprocalNear : |scale-1/root| ≤ reciprocalError) :
    0 < root ∧ |scale-1/q| ≤ reciprocalError + 2*sqrtError/floor^2 := by
  have low : -sqrtError ≤ root-q := (abs_le.mp rootNear).1
  have rootFloor : floor/2 ≤ root := by linarith
  have rootPos : 0 < root := (div_pos positive (by norm_num)).trans_le rootFloor
  have qPos := positive.trans_le qFloor
  have denomPos : 0 < root*q := mul_pos rootPos qPos
  have denomFloor : floor^2/2 ≤ root*q := by
    calc
      floor^2/2 = (floor/2)*floor := by ring
      _ ≤ root*q := mul_le_mul rootFloor qFloor positive.le rootPos.le
  have invNear : |1/root-1/q| ≤ 2*sqrtError/floor^2 := by
    rw [div_sub_div 1 1 rootPos.ne' qPos.ne', one_mul, mul_one,
      div_eq_mul_inv, abs_mul, abs_of_pos (inv_pos.mpr denomPos),
      ← div_eq_mul_inv, abs_sub_comm q root]
    calc
      |root-q|/(root*q) ≤ sqrtError/(root*q) :=
        div_le_div_of_nonneg_right rootNear denomPos.le
      _ ≤ sqrtError/(floor^2/2) := div_le_div_of_nonneg_left
        ((abs_nonneg _).trans rootNear) (div_pos (pow_pos positive 2) (by norm_num)) denomFloor
      _ = 2*sqrtError/floor^2 := by ring
  refine ⟨rootPos, ?_⟩
  rw [show scale-1/q = (scale-1/root)+(1/root-1/q) by ring]
  exact (abs_add_le ..).trans (add_le_add reciprocalNear invNear)

end CpuKrausPilot
namespace CpuKrausWeightLink

open Accumulation MeasurementRoundoff NativeCpuKrausWeight
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

-- Extensional support of the actual loop nest, not a replacement iteration order.
theorem address_hits (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (destination : Nat) :
    destination ∈ addresses len dim targets place ↔
      ∃ base < len, ∃ row < dim,
        targets.any (fun target => base.testBit target) = false ∧
        place base row = destination := by
  simp only [addresses, List.mem_flatMap, List.mem_range]
  constructor
  · rintro ⟨base, hbase, h⟩
    cases mask : targets.any (fun target => base.testBit target) with
    | false =>
      have hv : destination ∈ (List.range dim).map (place base) := by simpa only [mask, Bool.false_eq_true, ite_false] using h
      rcases List.mem_map.mp hv with ⟨row, hr, index⟩
      exact ⟨base,hbase,row,List.mem_range.mp hr,mask,index⟩
    | true => simp [mask] at h
  · rintro ⟨base,hbase,row,hrow,mask,index⟩
    refine ⟨base,hbase,?_⟩
    simp only [mask, Bool.false_eq_true, ite_false]
    exact List.mem_map.mpr ⟨row,List.mem_range.mpr hrow,index⟩

-- The two checks left for admitted bit reassembly are stated on individual
-- coordinates; callers need not assume the entire list permutation.
theorem addresses_permutation (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (range : ∀ base < len, ∀ row < dim,
      targets.any (fun target => base.testBit target) = false → place base row < len)
    (cover : ∀ i < len, ∃ base < len, ∃ row < dim,
      targets.any (fun target => base.testBit target) = false ∧ place base row = i)
    (unique : ∀ a < len, ∀ b < len, ∀ i < dim, ∀ j < dim,
      targets.any (fun target => a.testBit target) = false →
      targets.any (fun target => b.testBit target) = false →
      place a i = place b j → a = b ∧ i = j) :
    (addresses len dim targets place).Perm (List.range len) := by
  let rows (base : Nat) : List Nat :=
    if targets.any (fun target => base.testBit target) then []
    else (List.range dim).map (place base)
  have inRows (i base : Nat) (mem : i ∈ rows base) :
      ∃ row < dim, targets.any (fun target => base.testBit target) = false ∧ place base row = i := by
    unfold rows at mem
    split at mem
    · simp at mem
    · rename_i mask
      rcases List.mem_map.mp mem with ⟨row,hr,placed⟩
      exact ⟨row,List.mem_range.mp hr, Bool.eq_false_iff.mpr mask,placed⟩
  have noDup : (addresses len dim targets place).Nodup := by
    change ((List.range len).flatMap rows).Nodup
    apply List.nodup_flatMap.mpr
    constructor
    · intro base hb
      unfold rows
      split
      · simp
      · rename_i mask
        refine List.Nodup.map_on (fun i hi j hj eq => ?_) List.nodup_range
        exact (unique base (List.mem_range.mp hb) base (List.mem_range.mp hb)
          i (List.mem_range.mp hi) j (List.mem_range.mp hj)
          (Bool.eq_false_iff.mpr mask) (Bool.eq_false_iff.mpr mask) eq).2
    · apply List.pairwise_lt_range.imp_of_mem
      intro a b ha hb ordered
      apply List.disjoint_left.mpr
      intro x left right
      obtain ⟨i,hi,ma,ai⟩ := inRows x a left
      obtain ⟨j,hj,mb,bj⟩ := inRows x b right
      have e := unique a (List.mem_range.mp ha) b (List.mem_range.mp hb)
        i hi j hj ma mb (ai.trans bj.symm)
      exact (ne_of_lt ordered) e.1
  apply (List.perm_ext_iff_of_nodup noDup List.nodup_range).mpr
  intro i
  rw [address_hits, List.mem_range]
  constructor
  · rintro ⟨base,hb,row,hr,mask,rfl⟩
    exact range base hb row hr mask
  · exact cover i

private theorem sum_gap (xs : List Nat) (a b : Nat → F) (ε : F)
    (each : ∀ i ∈ xs, |a i - b i| ≤ ε) :
    |(xs.map a).sum-(xs.map b).sum| ≤ (xs.length : F)*ε := by
  induction xs with
  | nil => simp
  | cons i xs ih =>
    have x := each i (by simp)
    have t := ih (fun j hj => each j (by simp [hj]))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    rw [show a i+(xs.map a).sum-(b i+(xs.map b).sum) =
      (a i-b i)+((xs.map a).sum-(xs.map b).sum) by ring]
    exact (abs_add_le ..).trans ((add_le_add x t).trans_eq (by ring))

-- Keep the computational fold in the visited order; only permute its exact
-- comparison sum. The integer grid decodes with an explicit positive unit
-- and no assumption that an independent (e.g. normalized) ideal is dyadic.
theorem ordered_fold_bound (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (read : Nat → Contribution) (ideal : Nat → F) (unit leafErr : F) (round : Int → Int)
    (covers : List.Perm (addresses len dim targets place) (List.range len))
    (unitPositive : 0 < unit)
    (leaf : ∀ i < len, |unit * ((read i).exact : F) - ideal i| ≤ leafErr)
    (trace : traceBound round (terms len dim targets place read) ⟨0,0⟩)
    (last : Int)
    (finish : let s := (terms len dim targets place read).foldl (sourceStep round) ⟨0,0⟩
      within (sourceFinish round s) (s.main+s.correction) last) :
    let rows := terms len dim targets place read
    |unit * (reduce round rows : F) - ((List.range len).map ideal).sum| ≤
      unit * ((errorTotal rows+last : Int) : F) + (len : F)*leafErr := by
  let indices := addresses len dim targets place
  let rows := terms len dim targets place read
  have exactTerms : unit * (exactTotal rows : F) =
      (indices.map (fun i => unit * ((read i).exact : F))).sum := by
    simp [exactTotal,Int.cast_list_sum, List.map_map, List.sum_map_mul_left, Function.comp_def, rows, terms, indices]
  have sumOrder : (indices.map ideal).sum = ((List.range len).map ideal).sum :=
    (covers.map ideal).sum_eq
  have gap := sum_gap indices (fun i => unit * ((read i).exact : F)) ideal leafErr
    (fun i hi => leaf i (List.mem_range.mp (covers.mem_iff.mp hi)))
  have length : indices.length = len := covers.length_eq.trans (by simp)
  rw [length, ← exactTerms, sumOrder] at gap
  have finiteCore := generated_finish_error round rows trace last finish
  have core : |(reduce round rows : F)-(exactTotal rows : F)| ≤
      ((errorTotal rows+last : Int) : F) := by
    unfold within at finiteCore
    apply abs_le.mpr
    have lower : (((exactTotal rows - (errorTotal rows + last) : Int) : F)) ≤
        (reduce round rows : F) := by exact_mod_cast finiteCore.1
    have upper : (reduce round rows : F) ≤
        (((exactTotal rows + (errorTotal rows + last) : Int) : F)) := by exact_mod_cast finiteCore.2
    push_cast at lower upper ⊢
    constructor <;> linarith
  have scaled : |unit * (reduce round rows : F)-unit * (exactTotal rows : F)| ≤
        unit * ((errorTotal rows+last : Int) : F) := by
    rw [← mul_sub, abs_mul, abs_of_pos unitPositive]
    exact mul_le_mul_of_nonneg_left core unitPositive.le
  change |unit * (reduce round rows : F)-((List.range len).map ideal).sum| ≤ _
  rw [show unit * (reduce round rows : F)-((List.range len).map ideal).sum =
    (unit * (reduce round rows : F)-unit * (exactTotal rows : F)) +
    (unit * (exactTotal rows : F)-((List.range len).map ideal).sum) by ring]
  exact (abs_add_le ..).trans (add_le_add scaled gap)

omit [Field F] [LinearOrder F] [IsStrictOrderedRing F] in
theorem preview_invalid {E : Type} (error : E) (p : Option Int)
    (invalid : p = none ∨ ∃ w < 0, p = some w) : preview error p = .error error := by
  rcases invalid with h | ⟨w,negative,h⟩
  · simp [h,preview]
  · simp [h,preview,negative]

-- End at the actual preview guard and the selected normalization scale bound.
-- q is the mathematical positive root of the decoded machine norm, not the
-- *computed* root fed to recip. All machine operands remain explicit premises.
theorem preview_to_scale {E : Type}
    (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (read : Nat → Contribution) (ideal : Nat → F) (unit leafErr : F) (round : Int → Int)
    (covers : List.Perm (addresses len dim targets place) (List.range len))
    (unitPositive : 0 < unit)
    (leaf : ∀ i < len, |unit * ((read i).exact : F) - ideal i| ≤ leafErr)
    (trace : traceBound round (terms len dim targets place read) ⟨0,0⟩)
    (last : Int)
    (finish : let s := (terms len dim targets place read).foldl (sourceStep round) ⟨0,0⟩
      within (sourceFinish round s) (s.main+s.correction) last)
    (error : E) (floor p q root scale sqrtErr reciprocalErr : F)
    (rootIdeal : p^2 = ((List.range len).map ideal).sum)
    (rootRounded : q^2 = unit * (reduce round (terms len dim targets place read) : F))
    (pNonneg : 0 ≤ p) (qNonneg : 0 ≤ q)
    (floorPositive : 0 < floor)
    (margin : floor^2 + (unit * ((errorTotal (terms len dim targets place read)+last : Int) : F) +
      (len : F)*leafErr) ≤ ((List.range len).map ideal).sum)
    (sqrtLocal : |root-q| ≤ sqrtErr) (sqrtRoom : sqrtErr ≤ floor/2)
    (recipLocal : |scale-1/root| ≤ reciprocalErr) :
    let weight := reduce round (terms len dim targets place read)
    preview error (some weight) = .ok weight ∧ 0 < weight ∧
      floor ≤ p ∧ floor ≤ q ∧ 0 < root ∧
      |scale-1/q| ≤ reciprocalErr + 2*sqrtErr/floor^2 := by
  have normNear := ordered_fold_bound len dim targets place read ideal unit leafErr round covers
    unitPositive leaf trace last finish
  obtain ⟨lowP,lowQ,modelPositive⟩ := CpuKrausPilot.roots_from_mass_margin rootIdeal
    rootRounded pNonneg qNonneg floorPositive normNear margin
  have storedPositive : 0 < reduce round (terms len dim targets place read) := by
    exact_mod_cast (pos_of_mul_pos_right modelPositive unitPositive.le)
  have normalized := CpuKrausPilot.host_error_from_two_rounds floorPositive lowQ sqrtLocal sqrtRoom recipLocal
  exact ⟨by simp [preview,not_lt_of_ge storedPositive.le],storedPositive,lowP,lowQ,normalized⟩

#print axioms address_hits
#print axioms addresses_permutation
#print axioms ordered_fold_bound
#print axioms preview_invalid
#print axioms preview_to_scale
end CpuKrausWeightLink

open Aeneas Aeneas.Std NoiseBasisSplit NoiseActualSplit NoiseMachineReindex
open Noise.simulator.density CpuKrausWeightLink NativeCpuKrausWeight
namespace KrausAdmissionLayout

variable {n : Nat} (targets : Slice Usize) (fits : ∀ q ∈ targets.val, q.val < n)

private theorem wordBit (w : Usize) (k : Nat) : w.val.testBit k = w.bv.getLsbD k := by
  rw [← UScalar.bv_toNat, BitVec.testBit_toNat]

def coords (base row : Nat) : Coord (orderedTargets targets fits) :=
  (fun q => base.testBit q.val.val, fun j => row.testBit j.val)

noncomputable def place (base row : Nat) : Nat :=
  (encode (reassemble (orderedTargets targets fits) (coords targets fits base row))).val

def targetIndices : List Nat := targets.val.map (fun q => q.val)

private theorem clearBit (base : Nat)
    (clean : (targetIndices targets).any (fun bit => base.testBit bit) = false)
    (q : Usize) (member : q ∈ targets.val) :
    base.testBit q.val = false := by
  apply Bool.eq_false_iff.mpr
  exact List.any_eq_false.mp clean q.val (List.mem_map.mpr ⟨q,member,rfl⟩)

private theorem baseClean (nBound : n ≤ WordWidth)
    (x : Coord (orderedTargets targets fits)) :
    (targetIndices targets).any (fun bit => (baseOf targets fits x).val.testBit bit) = false := by
  apply List.any_eq_false.mpr
  intro b member
  obtain ⟨q,hq,rfl⟩ := List.mem_map.mp member
  have qi := fits q hq
  rw [wordBit, baseOf, encode_bit _ ⟨q.val, qi.trans_le nBound⟩, dite_eq_left qi]
  obtain ⟨j,hj,rfl⟩ := List.mem_iff_getElem.mp hq
  have someTarget : ¬∀ k, orderedTargets targets fits k ≠
      (⟨targets.val[j].val, qi⟩ : Fin n) := fun none => none ⟨j,hj⟩ rfl
  simp [someTarget]

private theorem reindex_coords (nBound : n ≤ WordWidth) (targetBound : targets.val.length ≤ WordWidth)
    (x : Coord (orderedTargets targets fits)) :
    coords targets fits (baseOf targets fits x).val (encode x.2).val = x := by
  apply Prod.ext
  · funext q
    change (baseOf targets fits x).val.testBit q.val.val = x.1 q
    rw [wordBit, baseOf, encode_bit _ ⟨q.val.val, q.val.isLt.trans_le nBound⟩,
      dite_eq_left q.val.isLt, dite_eq_left q.property]
  · funext j
    change (encode x.2).val.testBit j.val = x.2 j
    rw [wordBit, encode_bit _ ⟨j.val,j.isLt.trans_le targetBound⟩, dite_eq_left j.isLt]

-- A generic coordinate pair comes from an in-range clean spectator base and
-- the target-local word. No claim is made about a sorted floating-point fold.
theorem placed_coverage (nBound : n ≤ WordWidth) (targetBound : targets.val.length ≤ WordWidth)
    (unique : targets.val.Nodup) (i : Nat) (within : i < 2^n) :
    ∃ base < 2^n, ∃ row < 2^targets.val.length,
      (targetIndices targets).any (fun q => base.testBit q) = false ∧
      place targets fits base row = i := by
  let v : Fin (2^n) := ⟨i,within⟩
  let layout := equivalence (orderedTargets targets fits) (unique_orderedTargets targets fits unique)
  let x := layout ((finiteBasis n nBound).symm v)
  let base := (baseOf targets fits x).val
  let row := (encode x.2).val
  refine ⟨base,encode_bound nBound _,row,encode_bound targetBound x.2,
    baseClean targets fits nBound x,?_⟩
  change (encode (reassemble (orderedTargets targets fits) (coords targets fits base row))).val = i
  rw [reindex_coords targets fits nBound targetBound x]
  have decoded : layout.symm x = (finiteBasis n nBound).symm v := layout.symm_apply_apply _
  have bits : reassemble (orderedTargets targets fits) x = _ := decoded
  rw [bits]
  exact congrArg Fin.val ((finiteBasis n nBound).apply_symm_apply v)

-- Injectivity is on admitted clean and in-range coordinates, not arbitrary
-- unmasked machine integers.
theorem placed_injective (nBound : n ≤ WordWidth) (unique : targets.val.Nodup)
    {a b i j : Nat} (ha : a < 2^n) (hb : b < 2^n)
    (hi : i < 2^targets.val.length) (hj : j < 2^targets.val.length)
    (ma : (targetIndices targets).any (fun q => a.testBit q) = false)
    (mb : (targetIndices targets).any (fun q => b.testBit q) = false)
    (same : place targets fits a i = place targets fits b j) : a = b ∧ i = j := by
  let ca := coords targets fits a i
  let cb := coords targets fits b j
  let split := equivalence (orderedTargets targets fits) (unique_orderedTargets targets fits unique)
  have fullBits : reassemble (orderedTargets targets fits) ca =
      reassemble (orderedTargets targets fits) cb :=
    (finiteBasis n nBound).injective (Fin.ext same)
  have coordEq : ca = cb := split.symm.injective fullBits
  constructor
  · apply Nat.eq_of_testBit_eq
    intro k
    by_cases inside : k < n
    · by_cases target : ∃ q ∈ targets.val, q.val = k
      · obtain ⟨q,hq,rfl⟩ := target
        rw [clearBit targets a ma q hq, clearBit targets b mb q hq]
      · let u : Spectator (orderedTargets targets fits) :=
          ⟨⟨k,inside⟩, fun w eq => target
             ⟨targets.val[w.val],List.getElem_mem w.isLt,congrArg Fin.val eq⟩⟩
        exact congrArg (fun x : Coord (orderedTargets targets fits) => x.1 u) coordEq
    · have h := Nat.pow_le_pow_right (n := 2) (by decide) (Nat.le_of_not_gt inside)
      rw [Nat.testBit_lt_two_pow (ha.trans_le h), Nat.testBit_lt_two_pow (hb.trans_le h)]
  · apply Nat.eq_of_testBit_eq
    intro k
    by_cases within : k < targets.val.length
    · exact congrArg (fun x : Coord (orderedTargets targets fits) => x.2 ⟨k,within⟩) coordEq
    · have h := Nat.pow_le_pow_right (n := 2) (by decide) (Nat.le_of_not_gt within)
      rw [Nat.testBit_lt_two_pow (hi.trans_le h), Nat.testBit_lt_two_pow (hj.trans_le h)]

theorem admitted_visit_permutation (nBound : n ≤ WordWidth)
    (targetBound : targets.val.length ≤ WordWidth) (unique : targets.val.Nodup) :
    (addresses (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits)).Perm
      (List.range (2^n)) := by
  apply addresses_permutation
  · intro base _ row _ _
    exact encode_bound nBound _
  · exact placed_coverage targets fits nBound targetBound unique
  · intro a ha b hb i hi j hj ma mb same
    exact placed_injective targets fits nBound unique ha hb hi hj ma mb same

-- Tie the independent address to the previously lowered active embed_local.
theorem actual_placement (nBound : n ≤ WordWidth)
    (targetBound : targets.val.length ≤ WordWidth) (unique : targets.val.Nodup)
    (base row : Usize) (inRange : base.val < 2^n)
    (clean : (targetIndices targets).any (fun q => base.val.testBit q) = false) :
    embed_local base row targets ⦃ r => r.val = place targets fits base.val row.val ⦄ := by
  let out := encode (reassemble (orderedTargets targets fits) (coords targets fits base.val row.val))
  refine WP.spec_mono (exact_coordinates base row targets targetBound (fun q h => (fits q h).trans_le nBound)
    unique (fun q h => (wordBit base q.val).symm.trans (clearBit targets base.val clean q h)) out ?_ ?_) ?_
  · intro k untouched
    change (encode _).bv.getLsbD k.val = base.bv.getLsbD k.val
    rw [encode_bit _ k, ← wordBit]
    by_cases atReg : k.val < n
    · rw [dite_eq_left atReg]
      let u : Spectator (orderedTargets targets fits) := ⟨⟨k.val,atReg⟩, fun j linked =>
        untouched _ (List.getElem_mem j.isLt) (congrArg Fin.val linked).symm⟩
      exact reassemble_spectator (orderedTargets targets fits) _ u
    · rw [dite_eq_right atReg]
      exact (Nat.testBit_lt_two_pow (inRange.trans_le
        (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_gt atReg)))).symm
  · intro j
    let position := targets.val[j.val]
    have member : position ∈ targets.val := List.getElem_mem j.isLt
    have inside := fits position member
    change (encode _).bv.getLsbD position.val = row.bv.getLsbD j.val
    rw [encode_bit _ ⟨position.val,inside.trans_le nBound⟩,dite_eq_left inside, ← wordBit]
    exact reassemble_local (orderedTargets targets fits)
      (unique_orderedTargets targets fits unique) _ j
  · intro r hr
    exact congrArg (fun z : Usize => z.val) hr

-- Native caller's local dimensions and unique in-range ordered targets, not
-- a premise that the entire visit list was already proved a permutation.
theorem admitted_preview_to_scale {F E : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (nFits : n < WordWidth) (unique : targets.val.Nodup)
    (read : Nat → Accumulation.Contribution) (ideal : Nat → F) (unit leafErr : F)
    (round : Int → Int) (last : Int)
    (unitPositive : 0 < unit)
    (leaf : ∀ i < 2^n, |unit * ((read i).exact : F) - ideal i| ≤ leafErr)
    (trace : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      Accumulation.traceBound round rows ⟨0,0⟩)
    (finish : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      let s := rows.foldl (Accumulation.sourceStep round) ⟨0,0⟩
      MeasurementRoundoff.within (Accumulation.sourceFinish round s) (s.main+s.correction) last)
    (error : E) (floor p q root scale sqrtErr reciprocalErr : F)
    (rootIdeal : p^2 = ((List.range (2^n)).map ideal).sum)
    (rootRounded : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      q^2 = unit * (reduce round rows : F))
    (pNonneg : 0 ≤ p) (qNonneg : 0 ≤ q)
    (floorPositive : 0 < floor)
    (margin : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      floor^2 + (unit * ((Accumulation.errorTotal rows+last : Int) : F) +
        ((2^n : Nat) : F)*leafErr) ≤ ((List.range (2^n)).map ideal).sum)
    (sqrtLocal : |root-q| ≤ sqrtErr) (sqrtRoom : sqrtErr ≤ floor/2)
    (recipLocal : |scale-1/root| ≤ reciprocalErr) :
    let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
    let weight := reduce round rows
    preview error (some weight) = .ok weight ∧ 0 < weight ∧
      floor ≤ p ∧ floor ≤ q ∧ 0 < root ∧
      |scale-1/q| ≤ reciprocalErr + 2*sqrtErr/floor^2 := by
  have k : targets.val.length ≤ n := by
    simpa using Fintype.card_le_of_injective (orderedTargets targets fits)
      (unique_orderedTargets targets fits unique)
  exact CpuKrausWeightLink.preview_to_scale (2^n) (2^targets.val.length) (targetIndices targets)
    (place targets fits) read ideal unit leafErr round
    (admitted_visit_permutation targets fits nFits.le (k.trans nFits.le) unique)
    unitPositive leaf trace last finish error floor p q root scale sqrtErr reciprocalErr rootIdeal
    rootRounded pNonneg qNonneg floorPositive margin sqrtLocal sqrtRoom recipLocal

#print axioms admitted_visit_permutation
#print axioms actual_placement
#print axioms admitted_preview_to_scale
end KrausAdmissionLayout
