import Block.Funs
open Aeneas Aeneas.Std Block.simulator.density

namespace NoiseDiagonal

-- Positions, not values, determine traversal. The callback can reject a
-- malformed value; neither later cells nor a sampler are part of this pass.
def readUntil {T E S : Type} (read : Nat → T)
    (step : S → T → core.result.Result Unit E × S) (s : S) :
    List Nat → core.result.Result Unit E × S
  | [] => (.Ok (), s)
  | i :: rest =>
    match step s (read i) with
    | (.Ok (), next) => readUntil read step next rest
    | (.Err e, next) => (.Err e, next)

theorem actual_prefix {T E S : Type} (visit : core.ops.function.FnMut S T (core.result.Result Unit E))
    (step : S → T → core.result.Result Unit E × S)
    (leaf : ∀ s value, visit.call_mut s value = .ok (step s value))
    (matrix : Slice T) (len : Usize) (initial : S)
    (adequate : len.val*len.val ≤ matrix.val.length)
    (read : Nat → T)
    (layout : ∀ i, i < len.val → matrix.val[i*len.val+i]? = some (read i)) :
    visit_diagonal visit matrix len initial ⦃ out =>
      out = readUntil read step initial (List.range' 0 len.val) ⦄ := by
  let expect := readUntil read step initial (List.range' 0 len.val)
  let remaining (i : Usize) := List.range' i.val (len.val-i.val)
  let inv : S × Usize → Prop := fun (s,i) =>
    i.val ≤ len.val ∧ readUntil read step s (remaining i) = expect
  let measure : S × Usize → Nat := fun (_,i) => len.val-i.val
  unfold visit_diagonal visit_diagonal_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨state,b⟩ ⟨hb,he⟩
    unfold visit_diagonal_loop.body
    by_cases inside : b.val < len.val
    · have valid : b.val * len.val+b.val < matrix.val.length := calc
         _ < b.val * len.val+len.val := Nat.add_lt_add_left inside _
         _ = (b.val+1)*len.val := by rw [Nat.add_mul,Nat.one_mul]
         _ ≤ len.val*len.val := Nat.mul_le_mul_right _ (by omega)
         _ ≤ _ := adequate
      have hb' : b < len := by scalar_tac
      simp only [hb',↓reduceIte]
      step as ⟨product,prod_val⟩
      step as ⟨index,index_val⟩
      step as ⟨value,val_eq⟩
      have actual : value = read b.val := by
        have arr := layout b.val inside
        rw [← prod_val,← index_val,List.getElem?_eq_getElem (by scalar_tac)] at arr
        simpa [val_eq] using arr
      rw [leaf,actual]
      have rest :
          remaining b = b.val :: List.range' (b.val+1) (len.val-(b.val+1)) := by
        unfold remaining
        have count : len.val-b.val = len.val-(b.val+1)+1 := by omega
        rw [count,List.range'_succ]
      rw [rest] at he
      rcases hk : step state (read b.val) with ⟨result,next⟩
      cases result with
      | Ok u =>
        cases u
        simp [hk, readUntil, core.result.Result.Insts.CoreOpsTry.branch] at he ⊢
        step as ⟨j,next_val⟩
        exact ⟨⟨by omega, by simpa [remaining,next_val] using he⟩,
          by simp [measure,next_val]; omega⟩
      | Err e =>
        simpa [hk,readUntil,core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame,core.convert.FromSame.from] using he
    · have h : ¬b < len := by scalar_tac
      have z : len.val-b.val = 0 := by omega
      simpa [h,remaining,z,readUntil,expect] using he
  · exact ⟨by simp,by simp [remaining,expect]⟩

/-- info: 'NoiseDiagonal.actual_prefix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_prefix
end NoiseDiagonal
