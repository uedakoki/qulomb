import BasisSplit
import ActualSplit
open Aeneas Aeneas.Std
open Noise.simulator.density NoiseActualSplit NoiseBasisSplit
namespace NoiseMachineReindex

def orderedTargets {n : Nat} (targets : Slice Usize) (fits : ∀ q ∈ targets.val, q.val < n)
    (j : Fin targets.val.length) : Fin n :=
  ⟨targets.val[j.val].val, fits _ (List.getElem_mem j.isLt)⟩

theorem unique_orderedTargets {n : Nat} (targets : Slice Usize)
    (fits : ∀ q ∈ targets.val, q.val < n) (unique : targets.val.Nodup) :
    Function.Injective (orderedTargets targets fits) := by
  intro i j same
  apply Fin.ext
  have values := congrArg (fun (v : Fin n) => v.val) same
  have indexed : targets.val[i.val]'i.isLt = targets.val[j.val]'j.isLt :=
    UScalar.eq_of_val_eq values
  exact (List.Nodup.getElem_inj unique).mp indexed

def encode {n : Nat} (bits : Fin n → Bool) : Usize :=
  ⟨BitVec.ofFn (fun i => if h : i.val < n then bits ⟨i.val,h⟩ else false)⟩

theorem encode_bit {n : Nat} (bits : Fin n → Bool) (q : Fin WordWidth) :
    (encode bits).bv.getLsbD q.val = if h : q.val < n then bits ⟨q.val,h⟩ else false := by
  rw [BitVec.getLsbD_eq_getElem q.isLt]
  exact BitVec.getElem_ofFn _ _ q.isLt

-- clear target bits; the remaining projections are already grouped by the
-- coordinate type used for the sum reindexing theorem.
noncomputable def baseOf {n : Nat} (targets : Slice Usize) (fits : ∀ q ∈ targets.val, q.val < n)
    (c : Coord (orderedTargets targets fits)) : Usize :=
  encode (fun q : Fin n =>
    if h : ∀ j, orderedTargets targets fits j ≠ q then c.1 ⟨q,h⟩ else false)

theorem actual_basis_reassembly {n : Nat} (targets : Slice Usize) (nBound : n ≤ WordWidth)
    (fits : ∀ q ∈ targets.val, q.val < n) (hsize : targets.val.length ≤ WordWidth)
    (unique : targets.val.Nodup) (c : Coord (orderedTargets targets fits)) :
    embed_local (baseOf targets fits c) (encode c.2) targets ⦃ r =>
      r = encode (reassemble (orderedTargets targets fits) c) ⦄ := by
  classical
  have within : ∀ q ∈ targets.val, q.val < WordWidth := fun q h => lt_of_lt_of_le (fits q h) nBound
  have unique' := unique_orderedTargets targets fits unique
  apply exact_coordinates _ _ _ hsize within unique
  · intro q hq
    unfold baseOf
    obtain ⟨j,hj,rfl⟩ := List.mem_iff_getElem.mp hq
    have bottom := fits _ (List.getElem_mem hj)
    rw [encode_bit _ ⟨_, within _ (List.getElem_mem hj)⟩,dite_eq_left bottom]
    have no : ¬∀ j', orderedTargets targets fits j' ≠ (⟨_,bottom⟩ : Fin n) :=
      fun h => h ⟨j,hj⟩ rfl
    rw [dite_eq_right no]
  · intro q absent
    unfold baseOf
    rw [encode_bit _ q,encode_bit _ q]
    by_cases inside : q.val < n
    · rw [dite_eq_left inside,dite_eq_left inside]
      have keep (j : Fin targets.val.length) :
          orderedTargets targets fits j ≠ (⟨q.val,inside⟩ : Fin n) :=
        fun eq => absent _ (List.getElem_mem j.isLt) (congrArg Fin.val eq).symm
      rw [dite_eq_left keep]
      exact reassemble_spectator (orderedTargets targets fits) c ⟨_,keep⟩
    · rw [dite_eq_right inside,dite_eq_right inside]
  · intro j
    rw [encode_bit _ ⟨_, within _ (List.getElem_mem j.isLt)⟩,
      encode_bit _ ⟨j.val, lt_of_lt_of_le j.isLt hsize⟩]
    rw [dite_eq_left (fits _ (List.getElem_mem j.isLt)),dite_eq_left j.isLt]
    exact reassemble_local (orderedTargets targets fits) unique' c j

theorem encode_bound {n : Nat} (fits : n ≤ WordWidth) (bits : Fin n → Bool) :
    (encode bits).val < 2^n := by
  rw [← UScalar.bv_toNat]
  by_cases h : n < WordWidth
  · apply (BitVec.toNat_lt_iff_getLsbD_eq_false n h).mpr
    intro k
    by_cases hwidth : n+k < WordWidth
    · have notWithin : ¬n+k < n := by omega
      simp only [encode_bit bits ⟨n+k,hwidth⟩,dite_eq_right notWithin]
    · simp [show WordWidth ≤ n+k by omega]
  · have eq : n = WordWidth := by omega
    conv_rhs => rw [eq]
    exact (encode bits).bv.isLt

theorem encode_decode {n : Nat} (fits : n ≤ WordWidth) (word : Usize)
    (inRange : word.val < 2^n) :
    encode (fun i : Fin n => word.bv.getLsbD i.val) = word := by
  apply UScalar.eq_of_val_eq
  simp only [← UScalar.bv_toNat]
  congr 1
  apply BitVec.eq_of_getLsbD_eq
  intro k h
  rw [encode_bit _ ⟨k,h⟩]
  by_cases inside : k < n
  · rw [dite_eq_left inside]
  · rw [dite_eq_right inside]
    change k < WordWidth at h
    have hwidth : n < WordWidth := by omega
    have bh := (BitVec.toNat_lt_iff_getLsbD_eq_false n hwidth).mp
      (show word.bv.toNat < 2^n by simpa only [UScalar.bv_toNat] using inRange) (k-n)
    rw [show n+(k-n)=k by omega] at bh
    exact bh.symm

def finiteBasis (n : Nat) (fits : n ≤ WordWidth) : (Fin n → Bool) ≃ Fin (2^n) where
  toFun bits := ⟨(encode bits).val, encode_bound fits bits⟩
  invFun w := fun q => (UScalar.ofNatCore (ty := .Usize) w.val
    (lt_of_lt_of_le w.isLt (Nat.pow_le_pow_right (by decide) fits))).bv.getLsbD q.val
  left_inv bits := by
    funext q
    have dec : (UScalar.ofNatCore (ty := .Usize) (encode bits).val
        (lt_of_lt_of_le (encode_bound fits bits) (Nat.pow_le_pow_right (by decide) fits))) =
        encode bits := by
      apply UScalar.eq_of_val_eq
      rfl
    change (UScalar.ofNatCore (ty := .Usize) (encode bits).val _).bv.getLsbD q.val = _
    rw [dec,encode_bit bits ⟨q.val,lt_of_lt_of_le q.isLt fits⟩,dite_eq_left q.isLt]
  right_inv w := by
    apply Fin.ext
    let word : Usize := UScalar.ofNatCore w.val
      (lt_of_lt_of_le w.isLt (Nat.pow_le_pow_right (by decide) fits))
    change (encode (fun q : Fin n => word.bv.getLsbD q.val)).val = _
    rw [encode_decode fits word (by exact w.isLt)]
    rfl

-- This is the actual kernel's finite basis domain (0 .. 2^n), with each
-- coordinate represented once. Each summoned index is exactly the source
-- embedding from actual_basis_reassembly, not a sorted approximation.
theorem native_basis_sum {n : Nat} (targets : Slice Usize) (nBound : n ≤ WordWidth)
    (fits : ∀ q ∈ targets.val, q.val < n) (unique : targets.val.Nodup)
    (f : Fin (2^n) → ℚ) :
    (∑ i, f i) = ∑ p : Coord (orderedTargets targets fits),
      f (finiteBasis n nBound (reassemble (orderedTargets targets fits) p)) := by
  classical
  have unique' := unique_orderedTargets targets fits unique
  let e := (finiteBasis n nBound).symm.trans (equivalence (orderedTargets targets fits) unique')
  apply Finset.sum_equiv e (by simp)
  intro i _
  have inv := (equivalence (orderedTargets targets fits) unique').left_inv ((finiteBasis n nBound).symm i)
  change reassemble (orderedTargets targets fits) (e i) = _ at inv
  rw [inv, Equiv.apply_symm_apply]

/-- info: 'NoiseMachineReindex.actual_basis_reassembly' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_basis_reassembly
/-- info: 'NoiseMachineReindex.native_basis_sum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms native_basis_sum
end NoiseMachineReindex
