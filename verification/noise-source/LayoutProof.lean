import Noise.Funs
open Aeneas Aeneas.Std Noise.simulator.density
namespace NoiseLayout

-- Local bit i is applied at the i-th *listed* target.
def deposit (bits : BitVec System.Platform.numBits) (offset : Nat) (acc : BitVec System.Platform.numBits) : List Usize → BitVec System.Platform.numBits
  | [] => acc
  | dst :: rest =>
    deposit bits (offset+1) (if bits.getLsbD offset then acc ||| ((1 : BitVec System.Platform.numBits) <<< dst.val) else acc) rest

theorem embed_source (base bits : Usize) (targets : Slice Usize)
    (hsize : targets.val.length ≤ System.Platform.numBits)
    (hvalid : ∀ q ∈ targets.val, q.val < System.Platform.numBits) :
    embed_local base bits targets ⦃ result => result.bv = deposit bits.bv 0 base.bv targets.val ⦄ := by
  let expected := deposit bits.bv 0 base.bv targets.val
  let inv : Usize × Usize → Prop := fun (acc,i) =>
    i.val ≤ targets.val.length ∧
      deposit bits.bv i.val acc.bv (targets.val.drop i.val) = expected
  let measure : Usize × Usize → Nat := fun (_,i) => targets.val.length-i.val
  unfold embed_local embed_local_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨acc,i⟩ ⟨hindex,hEq⟩
    unfold embed_local_loop.body
    by_cases hi : i.val < targets.val.length
    · have hg : i < Slice.len targets := by scalar_tac
      simp only [hg, ↓reduceIte]
      have iw : i.val < System.Platform.numBits := by omega
      step as ⟨shift, shifted, _⟩
      let q := targets.val[i.val]
      have qwidth : q.val < System.Platform.numBits := hvalid q (List.getElem_mem _)
      have hs : ((shift &&& 1#usize) = 1#usize) = bits.bv.getLsbD i.val := by
        rw [propext ⟨congrArg UScalar.val, UScalar.eq_of_val_eq⟩]
        simp only [UScalar.val_and, shifted, show (1#usize : Usize).val = 1 by scalar_tac, Nat.and_one_is_mod, BitVec.getLsbD, Nat.testBit_eq_decide_div_mod_eq,
          Nat.shiftRight_eq_div_pow, UScalar.bv_toNat, decide_eq_true_eq]
      simp [lift, hs]
      by_cases hb : bits.bv.getLsbD i.val
      · simp only [hb, ↓reduceIte]
        step
        step
        step
        rw [List.drop_eq_getElem_cons hi] at hEq
        simp only [deposit,hb,↓reduceIte] at hEq
        refine ⟨⟨by omega, ?_⟩, by simp only [measure,bit1_post]; omega⟩
        simp only [bit1_post]
        change deposit bits.bv (i.val+1) (acc.bv ||| x.bv) _ = _
        simp only [x_post1, index1_post]
        have iw_gt : 0 < System.Platform.numBits := by omega
        have one : (1#usize : Usize).bv = (1 : BitVec System.Platform.numBits) := by
          apply BitVec.eq_of_toNat_eq
          simp only [UScalar.bv_toNat]
          have h : (1#usize : Usize).val = 1 := by scalar_tac
          exact h.trans (BitVec.toNat_one iw_gt).symm
        simp only [one]
        exact hEq
      · simp only [hb, Bool.false_eq_true, ↓reduceIte]
        step
        rw [List.drop_eq_getElem_cons hi] at hEq
        simp only [deposit,hb,Bool.false_eq_true,↓reduceIte] at hEq
        exact ⟨⟨by omega, by simpa only [index1_post] using hEq⟩,
          by simp only [measure,index1_post]; omega⟩
    · have hg : ¬ i < Slice.len targets := by scalar_tac
      have hdrop : targets.val.drop i.val = [] := List.drop_eq_nil_of_le (by omega)
      simpa [hg, hdrop, deposit] using hEq
  · exact ⟨by simp, by simp [expected]⟩
theorem deposit_bit (bits acc : BitVec System.Platform.numBits) (i k : Nat)
    (qs : List Usize) (inside : k < System.Platform.numBits) :
    (deposit bits i acc qs).getLsbD k =
      (acc.getLsbD k || (qs.zipIdx i).any (fun (q,j) => decide (k = q.val) && bits.getLsbD j)) := by
  have positive : 0 < System.Platform.numBits := by omega
  induction qs generalizing i acc with
  | nil => simp [deposit]
  | cons dst rest ih =>
    have single : ((1 : BitVec System.Platform.numBits) <<< dst.val).getLsbD k =
        decide (k = dst.val) := by
      change (1#System.Platform.numBits <<< dst.val).getLsbD k = _
      rw [BitVec.getLsbD_shiftLeft,BitVec.getLsbD_one]
      by_cases e : k = dst.val
      · subst k; simp [inside, positive]
      · by_cases lt : k < dst.val
        · simp [lt,e]
        · have ne : k - dst.val ≠ 0 := by omega
          simp [inside, positive, lt, ne, e]
    simp only [deposit, List.zipIdx_cons,List.any_cons]
    cases bits.getLsbD i <;> simp only [ Bool.false_eq_true, ↓reduceIte, ih,
      BitVec.getLsbD_or, single, Bool.and_false, Bool.and_true,
      Bool.false_or, Bool.or_assoc]


theorem source_bits (base bits : Usize) (targets : Slice Usize)
    (hsize : targets.val.length ≤ System.Platform.numBits)
    (hvalid : ∀ q ∈ targets.val, q.val < System.Platform.numBits) :
    embed_local base bits targets ⦃ result =>
      ∀ k < System.Platform.numBits,
        result.bv.getLsbD k =
          (base.bv.getLsbD k ||
            (targets.val.zipIdx 0).any (fun (q,j) => decide (k = q.val) && bits.bv.getLsbD j)) ⦄ := by
  eapply WP.spec_mono
  · exact embed_source base bits targets hsize hvalid
  · intro r hr k hk
    rw [hr, deposit_bit _ _ _ _ _ hk]

/-- info: 'NoiseLayout.source_bits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms source_bits
end NoiseLayout
