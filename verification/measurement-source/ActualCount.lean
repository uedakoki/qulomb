import ExistingCount.Funs
open Aeneas Aeneas.Std
open QulombExistingCount.simulator.cpu.sampling
namespace ActualCount

def decodeRow {K : Type} (row : K × Usize) : K × Nat := (row.1, row.2.val)

def model {K : Type} [DecidableEq K] (key : K) (limit : Nat) :
    List (K × Nat) → CountUpdate × List (K × Nat)
  | [] => (.Missing, [])
  | (k, n) :: rest =>
    if k = key then
      if n < limit then (.Incremented, (k,n+1) :: rest)
      else (.Overflow, (k,n) :: rest)
    else
      let (status, tail) := model key limit rest
      (status, (k,n) :: tail)

def expectedAt {K : Type} [DecidableEq K] (key : K) (rows : List (K × Usize)) (i : Nat) :
    CountUpdate × List (K × Nat) :=
  let (status, tail) := model key Usize.max ((rows.drop i).map decodeRow)
  (status, (rows.take i).map decodeRow ++ tail)

theorem update_source_loop {K : Type} [DecidableEq K] (inst : core.cmp.PartialEq K K)
    (eqSpec : ∀ x y, inst.eq x y = .ok (decide (x = y)))
    (counts : Slice (K × Usize)) (key : K) (start : Usize) (hstart : start.val ≤ counts.val.length) :
    update_existing_count_loop inst counts key start
      ⦃ out => (out.1, out.2.val.map decodeRow) = expectedAt key counts.val start.val ⦄ := by
  let exp := expectedAt key counts.val start.val
  let inv : Usize → Prop := fun i => i.val ≤ counts.val.length ∧ expectedAt key counts.val i.val = exp
  let measure := fun (i : Usize) => counts.val.length-i.val
  unfold update_existing_count_loop
  apply loop.spec_decr_nat measure inv
  · intro i ⟨valid, ih⟩
    change expectedAt key counts.val i.val = expectedAt key counts.val start.val at ih
    unfold update_existing_count_loop.body
    by_cases h : i.val < counts.val.length
    · have indexed : i < Slice.len counts := by scalar_tac
      simp only [indexed, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec counts i h)
      intro entry hentry
      subst entry
      rcases hrow : counts.val[i.val]'h with ⟨k,n⟩
      have drop : counts.val.drop i.val = (k,n) :: counts.val.drop (i.val+1) := by
        rw [List.drop_eq_getElem_cons h, hrow]
      by_cases found : k = key
      · simp [eqSpec, found, lift]
        have hn := Usize.checked_add_bv_spec n 1#usize
        cases sum : n.checked_add 1#usize with
        | none =>
          simp only [sum] at hn
          have ht : (1#usize).val = 1 := by simp
          have hn' : ¬ n.val < Usize.max := by omega
          simp [WP.spec_ok]
          rw [← ih]
          unfold expectedAt
          rw [drop]
          have parts : (counts.val.take i.val).map decodeRow ++
              ((k,n) :: counts.val.drop (i.val+1)).map decodeRow = counts.val.map decodeRow := by
            rw [← drop, ← List.map_append, List.take_append_drop]
          simp [model, decodeRow, found, hn']
          simpa [decodeRow, found] using parts.symm
        | some next =>
          simp only [sum] at hn
          have ht : (1#usize).val = 1 := by simp
          have nn : next.val = n.val + 1 := by omega
          have bounds : n.val < Usize.max := by omega
          apply WP.spec_bind (Slice.index_mut_usize_spec counts i h)
          rintro ⟨elem, back⟩ ⟨helem, hback⟩
          rw [hrow] at helem
          subst elem
          subst back
          simp [WP.spec_ok]
          rw [← ih]
          simp [expectedAt, drop, decodeRow, model, found, bounds,
            List.set_eq_take_append_cons_drop, h, nn]
      · simp [eqSpec, found]
        step
        refine ⟨⟨by omega, ?_⟩, ?_⟩
        · change expectedAt key counts.val row1.val = expectedAt key counts.val start.val
          rw [row1_post, ← ih]
          unfold expectedAt
          rw [drop, List.take_succ_eq_append_getElem h, hrow]
          cases hm : model key Usize.max ((List.drop (i.val + 1) counts.val).map decodeRow)
          simp [model, decodeRow, found, -List.map_drop, hm]
        · change counts.val.length-row1.val < counts.val.length-i.val
          omega
    · have indexed : ¬ i < Slice.len counts := by scalar_tac
      simp only [indexed, ↓reduceIte, WP.spec_ok]
      rw [← ih]
      simp [expectedAt, model, List.drop_eq_nil_of_le (by omega : counts.val.length ≤ i.val),
        List.take_of_length_le (by omega : counts.val.length ≤ i.val)]
  · exact ⟨hstart, rfl⟩

theorem update_source {K : Type} [DecidableEq K] (inst : core.cmp.PartialEq K K)
    (eqSpec : ∀ x y, inst.eq x y = .ok (decide (x = y)))
    (counts : Slice (K × Usize)) (key : K) :
    update_existing_count inst counts key
      ⦃ out => (out.1, out.2.val.map decodeRow) = model key Usize.max (counts.val.map decodeRow) ⦄ := by
  unfold update_existing_count
  simpa [expectedAt] using update_source_loop inst eqSpec counts key 0#usize (by simp)

#print axioms update_source
end ActualCount
