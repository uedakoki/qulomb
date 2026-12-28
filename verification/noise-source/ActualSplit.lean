import LayoutProof
open Aeneas Aeneas.Std
open Noise.simulator.density
namespace NoiseActualSplit

abbrev WordWidth := System.Platform.numBits

private def targetBits (bits : Usize) (targets : Slice Usize) (k : Nat) : Bool :=
  (targets.val.zipIdx 0).any (fun (q,j) => decide (k = q.val) && bits.bv.getLsbD j)

private theorem target_projection (bits : Usize) (targets : Slice Usize)
    (unique : targets.val.Nodup) (i : Fin targets.val.length) :
    targetBits bits targets targets.val[i.val].val = bits.bv.getLsbD i.val := by
  apply Bool.eq_iff_iff.mpr
  rw [targetBits, List.any_eq_true]
  constructor
  · rintro ⟨⟨q,j⟩,hmem,htrue⟩
    obtain ⟨_,hj,hq⟩ := List.mem_zipIdx hmem
    simp only [Nat.zero_add,Nat.sub_zero] at hj hq
    simp only [Bool.and_eq_true,decide_eq_true_eq] at htrue
    have he : targets.val[i.val] = targets.val[j] := by
      rw [← hq]
      apply UScalar.eq_of_val_eq
      exact htrue.1
    have eq := (List.Nodup.getElem_inj unique).mp he
    simpa only [eq] using htrue.2
  · intro one
    have hi : i.val < (targets.val.zipIdx 0).length := by simp [i.isLt]
    have member := List.getElem_mem hi
    simp only [List.getElem_zipIdx,Nat.zero_add] at member
    exact ⟨(targets.val[i.val],i.val),member,by simp [one]⟩

private theorem spectator_projection (bits : Usize) (targets : Slice Usize) (k : Nat)
    (notTarget : ∀ q ∈ targets.val, k ≠ q.val) : targetBits bits targets k = false := by
  apply Bool.eq_false_iff.mpr
  intro present
  obtain ⟨⟨q,j⟩,hmem,htrue⟩ := List.any_eq_true.mp present
  obtain ⟨_,hj,hq⟩ := List.mem_zipIdx hmem
  simp only [Nat.zero_add,Nat.sub_zero] at hj hq
  simp only [Bool.and_eq_true,decide_eq_true_eq] at htrue
  rw [hq] at htrue
  exact notTarget _ (List.getElem_mem hj) htrue.1

-- Sound and complete projection description of the actual embedding, not
-- general finite-width equivalence of arbitrary host/device layouts.
theorem coordinates (base bits : Usize) (targets : Slice Usize)
    (hsize : targets.val.length ≤ WordWidth)
    (hvalid : ∀ q ∈ targets.val, q.val < WordWidth)
    (unique : targets.val.Nodup)
    (clean : ∀ q ∈ targets.val, base.bv.getLsbD q.val = false) :
    embed_local base bits targets ⦃ r =>
      (∀ i : Fin WordWidth, (∀ q ∈ targets.val, i.val ≠ q.val) →
        r.bv.getLsbD i.val = base.bv.getLsbD i.val) ∧
      (∀ i : Fin targets.val.length,
        r.bv.getLsbD targets.val[i.val].val = bits.bv.getLsbD i.val) ⦄ := by
  apply WP.spec_mono (NoiseLayout.source_bits base bits targets hsize hvalid)
  intro r hr
  constructor
  · intro i hs
    rw [hr _ i.isLt]
    change (base.bv.getLsbD i.val || targetBits bits targets i.val) = _
    simp [spectator_projection bits targets _ hs]
  · intro i
    rw [hr _ (hvalid _ (List.getElem_mem i.isLt)),clean _ (List.getElem_mem i.isLt)]
    change (false || targetBits bits targets targets.val[i.val].val) = _
    exact target_projection bits targets unique i

-- Reassembling a given pair of projections is unique.
theorem exact_coordinates (base bits : Usize) (targets : Slice Usize)
    (hsize : targets.val.length ≤ WordWidth)
    (hvalid : ∀ q ∈ targets.val, q.val < WordWidth)
    (unique : targets.val.Nodup)
    (clean : ∀ q ∈ targets.val, base.bv.getLsbD q.val = false)
    (index : Usize)
    (preserve : ∀ i : Fin WordWidth, (∀ q ∈ targets.val, i.val ≠ q.val) →
        index.bv.getLsbD i.val = base.bv.getLsbD i.val)
    (put : ∀ i : Fin targets.val.length,
        index.bv.getLsbD targets.val[i.val].val = bits.bv.getLsbD i.val) :
    embed_local base bits targets ⦃ r => r = index ⦄ := by
  apply WP.spec_mono (coordinates base bits targets hsize hvalid unique clean)
  intro r ⟨keeps,targetsFromLocal⟩
  apply UScalar.eq_of_val_eq
  simp only [← UScalar.bv_toNat]
  congr 1
  apply BitVec.eq_of_getLsbD_eq
  intro k hk
  by_cases target : ∃ q ∈ targets.val, k = q.val
  · obtain ⟨q,hmem,rfl⟩ := target
    obtain ⟨i,hi,rfl⟩ := List.mem_iff_getElem.mp hmem
    exact (targetsFromLocal ⟨i,hi⟩).trans (put ⟨i,hi⟩).symm
  · have h q hq hn := target ⟨q,hq,hn⟩
    exact (keeps ⟨k,hk⟩ h).trans (preserve ⟨k,hk⟩ h).symm

/-- info: 'NoiseActualSplit.coordinates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coordinates
/-- info: 'NoiseActualSplit.exact_coordinates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms exact_coordinates
end NoiseActualSplit
