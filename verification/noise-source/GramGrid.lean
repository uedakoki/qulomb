import Grid.Funs
open Aeneas Aeneas.Std Grid.simulator.density
namespace NoiseGramGrid

def rectangle (rows columns : Nat) : List (Nat × Nat) :=
  (List.range' 0 rows).flatMap fun r => (List.range columns).map (r, ·)

def pending (rows columns row column : Nat) : List (Nat × Nat) :=
  if row < rows then
    ((List.range' column (columns-column)).map (row, ·)) ++
      (List.range' (row+1) (rows-(row+1))).flatMap (fun r => (List.range columns).map (r, ·))
  else []

def run {S E : Type} (step : S → Nat × Nat → core.result.Result Unit E × S) (s : S) :
    List (Nat × Nat) → core.result.Result Unit E × S
  | [] => (.Ok (),s)
  | p :: ps => match step s p with
    | (.Ok (),next) => run step next ps
    | (.Err e,next) => (.Err e,next)

private theorem rest_next (rows columns row column : Nat)
    (hr : row < rows) (hc : column < columns) :
    pending rows columns row column = (row,column) ::
      (if column+1 = columns then pending rows columns (row+1) 0
       else pending rows columns row (column+1)) := by
  have count : columns-column = (columns-(column+1))+1 := by omega
  unfold pending
  simp only [hr,↓reduceIte]
  rw [count,List.range'_succ,List.map_cons,List.cons_append]
  split
  · rename_i ends
    rw [show columns-(column+1)=0 by omega]
    simp only [List.range'_zero,List.map_nil,List.nil_append]
    by_cases h : row+1 < rows
    · simp only [h,↓reduceIte,Nat.sub_zero,← List.range_eq_range']
      have countRow : rows-(row+1) = (rows-(row+1+1))+1 := by omega
      rw [countRow,List.range'_succ,List.flatMap_cons]
    · have no : rows-(row+1) = 0 := by omega
      simp [h,no]
  · rfl

private theorem initial_pending (rows columns : Nat) :
    pending rows columns 0 0 = rectangle rows columns := by
  unfold pending rectangle
  split
  · rename_i positive
    simp only [Nat.sub_zero, Nat.zero_add]
    conv_rhs => rw [show rows = (rows-1)+1 by omega,List.range'_succ,List.flatMap_cons]
    simp only [Nat.zero_add, ← List.range_eq_range']
  · have hz : rows = 0 := by omega
    simp [hz]

theorem source_grid {S E : Type}
    (callback : core.ops.function.FnMut S (Usize × Usize) (core.result.Result Unit E))
    (visit : S → Nat × Nat → core.result.Result Unit E × S)
    (leaf : ∀ s (r c : Usize), callback.call_mut s (r,c) = .ok (visit s (r.val,c.val)))
    (rows columns : Usize) (initial : S) :
    try_each_gram_pair callback rows columns initial ⦃ out =>
      out = run visit initial (rectangle rows.val columns.val) ⦄ := by
  unfold try_each_gram_pair
  by_cases hc : columns = 0#usize
  · have nones (xs : List Nat) : xs.flatMap (fun _ => ([] : List (Nat × Nat))) = [] := by
      induction xs <;> simp_all
    simp [hc,rectangle,nones,run]
  · simp only [hc,↓reduceIte]
    have ncols : 0 < columns.val := by scalar_tac
    let expected := run visit initial (rectangle rows.val columns.val)
    let inv : S × Usize × Usize → Prop := fun (s,r,c) =>
      c.val < columns.val ∧ r.val ≤ rows.val ∧
      run visit s (pending rows.val columns.val r.val c.val) = expected
    let measure : S × Usize × Usize → Nat := fun (_,r,c) =>
      (rows.val-r.val)*columns.val-c.val
    unfold try_each_gram_pair_loop
    apply loop.spec_decr_nat measure inv
    · rintro ⟨s,r,c⟩ ⟨hc,hr,he⟩
      unfold try_each_gram_pair_loop.body
      by_cases active : r.val < rows.val
      · have a : r < rows := by scalar_tac
        simp only [a,↓reduceIte]
        rw [leaf]
        rw [rest_next _ _ _ _ active hc] at he
        rcases hv : visit s (r.val,c.val) with ⟨result,next⟩
        cases result with
        | Err e =>
          simpa [run,hv,core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
            core.convert.FromSame,core.convert.FromSame.from] using he
        | Ok ok =>
          cases ok
          simp [run,hv,core.result.Result.Insts.CoreOpsTry.branch] at he ⊢
          step
          have val : column1.val = c.val+1 := by scalar_tac
          have predicate : column1 = columns ↔ c.val+1 = columns.val := by
            rw [← val]
            exact ⟨congrArg UScalar.val,UScalar.eq_of_val_eq⟩
          by_cases ends : c.val+1 = columns.val
          · simp only [predicate,ends,↓reduceIte] at he ⊢
            step
            refine ⟨⟨by scalar_tac,by scalar_tac,?_⟩,?_⟩
            · simpa only [show row1.val = r.val+1 by scalar_tac,show (0#usize:Usize).val=0 by scalar_tac] using he
            · simp only [measure, show row1.val=r.val+1 by scalar_tac,
                show (0#usize:Usize).val=0 by scalar_tac,Nat.sub_zero]
              have remaining : rows.val-r.val = (rows.val-(r.val+1))+1 := by omega
              rw [remaining,Nat.add_mul,Nat.one_mul]
              omega
          · simp only [predicate,ends,↓reduceIte] at he ⊢
            simp only [WP.spec_ok]
            refine ⟨⟨by scalar_tac,hr,?_⟩,?_⟩
            · simpa only [val] using he
            · simp only [measure,val]
              have remaining : rows.val-r.val = (rows.val-(r.val+1))+1 := by omega
              rw [remaining,Nat.add_mul,Nat.one_mul]
              omega
      · have a : ¬r < rows := by scalar_tac
        simpa [a,pending,active,run] using he
    · refine ⟨by scalar_tac,by scalar_tac,?_⟩
      simp only [show (0#usize : Usize).val=0 by scalar_tac,initial_pending,expected]

private theorem visits_all_on_success {S E : Type}
    (visit : S → Nat × Nat → core.result.Result Unit E × S)
    (passed : Nat × Nat → Prop) (result : ∀ s p, (visit s p).1 = .Ok () → passed p)
    (initial : S) (entries : List (Nat × Nat)) :
    (run visit initial entries).1 = .Ok () → ∀ p ∈ entries, passed p := by
  induction entries generalizing initial with
  | nil => simp
  | cons p ps ih =>
    rcases h : visit initial p with ⟨answer,next⟩
    cases answer with
    | Err e => simp [run,h]
    | Ok success =>
      cases success
      intro successful q member
      rcases List.mem_cons.mp member with rfl | tail
      · exact result initial q (congrArg Prod.fst h)
      · exact ih next (by simpa [run,h] using successful) q tail

-- The caller's accepted branch is justified for *every* Gram component,
-- not simply all components that happened to be visited by a broken loop.
theorem successful_grid_checks_every_entry {S E : Type}
    (callback : core.ops.function.FnMut S (Usize × Usize) (core.result.Result Unit E))
    (visit : S → Nat × Nat → core.result.Result Unit E × S) (passed : Nat × Nat → Prop)
    (leaf : ∀ s (r c : Usize), callback.call_mut s (r,c) = .ok (visit s (r.val,c.val)))
    (branch : ∀ s p, (visit s p).1 = .Ok () → passed p)
    (rows columns : Usize) (initial : S) :
    try_each_gram_pair callback rows columns initial ⦃ out =>
      out.1 = .Ok () → ∀ p ∈ rectangle rows.val columns.val, passed p ⦄ := by
  apply WP.spec_mono (source_grid callback visit leaf rows columns initial)
  intro out h
  rw [h]
  exact visits_all_on_success visit passed branch initial _

/-- info: 'NoiseGramGrid.successful_grid_checks_every_entry' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms successful_grid_checks_every_entry

/-- info: 'NoiseGramGrid.source_grid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms source_grid
end NoiseGramGrid
