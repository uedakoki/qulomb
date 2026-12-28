import Geometry.Funs

open Aeneas Aeneas.Std
open MetalGeometry

theorem actual_buffer_product (shots span : Usize) (op : Str) :
    simulator.resource.checked_metal_shot_elements shots span op
      ⦃ out => match out with
        | .Ok value => value.val = shots.val * span.val
        | .Err e => e = .ResourceSizeOverflow op ∧ Usize.max < shots.val * span.val ⦄ := by
  unfold simulator.resource.checked_metal_shot_elements
  have product := Usize.checked_mul_bv_spec shots span
  cases h : Usize.checked_mul shots span <;> simp [h] at product <;>
    simp [Aeneas.Std.core.option.Option.ok_or, Aeneas.Std.lift, product, WP.spec_ok]

#print axioms actual_buffer_product

set_option maxHeartbeats 5000000 in
theorem actual_grid_covers_active_and_idle (work : Usize) (units maxX : U32)
    (positive : 0 < work.val) (unitNonzero : 0 < units.val)
    (limit : work.val ≤ maxX.val * units.val)
    (fit : work.val + units.val - 1 ≤ Usize.max) :
    simulator.resource.MetalShotGrid.checked work units maxX
      ⦃ outcome => ∃ grid,
        outcome = .Ok grid ∧
        grid.cubes.val ≤ maxX.val ∧
        work.val ≤ grid.cubes.val * units.val ∧
        grid.cubes.val * units.val < work.val + units.val ∧
        grid.last_index.val + 1 = grid.cubes.val * units.val ⦄ := by
  unfold simulator.resource.MetalShotGrid.checked
  step as ⟨unitsSize, hu⟩
  have huval : unitsSize.val = units.val := by scalar_tac
  have hunz : unitsSize ≠ 0#usize := by scalar_tac
  simp only [hunz, ↓reduceIte]
  step with core.num.Usize.div_ceil.spec_bounds as ⟨needed, hlo, hhi⟩
  simp only [huval] at hlo hhi
  have hneed : needed.val ≤ maxX.val := by
    by_contra hn
    have hm := Nat.mul_le_mul_right units.val (Nat.succ_le_of_lt (Nat.lt_of_not_ge hn))
    rw [Nat.succ_mul] at hm
    omega
  have hfit : needed.val ≤ U32.max := by scalar_tac
  step as ⟨enc, he⟩
  obtain ⟨count, eqEnc, hcount⟩ := he hfit
  rw [eqEnc]
  simp [core.result.Result.map_err, core.result.Result.Insts.CoreOpsTry.branch]
  have hc : ¬ maxX.val < count.val := by omega
  have hn : needed.val ≠ 0 := by
    intro hz
    simp [hz] at hlo
    omega
  have hcountnz : count ≠ 0#u32 := by scalar_tac
  simp only [hc, ite_false, hcountnz]
  step as ⟨hostCount, hhost⟩
  have hostval : hostCount.val = count.val := by scalar_tac
  step as ⟨predCount, hpred⟩
  have minimum : units.val ≤ needed.val * units.val := by
    have one : 1 ≤ needed.val := by omega
    simpa using Nat.mul_le_mul_right units.val one
  have shape : predCount.val * unitsSize.val + (unitsSize.val-1) + 1 =
      needed.val * units.val := by
    rw [hpred, hostval, hcount, huval, Nat.sub_mul, Nat.one_mul]
    omega
  have padded_le : predCount.val * unitsSize.val + (unitsSize.val-1) ≤ Usize.max := by
    have hb := Nat.sub_le_sub_right (Nat.le_of_lt hhi) 1
    rw [← shape, Nat.add_sub_cancel] at hb
    exact hb.trans fit
  have hmul := Usize.checked_mul_bv_spec predCount unitsSize
  cases hx : Usize.checked_mul predCount unitsSize with
  | none =>
    simp only [hx] at hmul
    exact False.elim (Nat.not_lt_of_ge ((Nat.le_add_right _ _).trans padded_le) hmul)
  | some offset =>
    simp only [hx] at hmul
    simp only [lift, core.option.Option.and_then]
    simp only [simulator.resource.MetalShotGrid.checked.closure_1.Insts.CoreOpsFunctionFnOnceTupleUsizeOptionUsize.call_once]
    step as ⟨unitPred, hup⟩
    have hadd := Usize.checked_add_bv_spec offset unitPred
    cases ha : Usize.checked_add offset unitPred with
    | none =>
      simp only [ha] at hadd
      rw [hmul.2.1, hup] at hadd
      exact False.elim (Nat.not_lt_of_ge padded_le hadd)
    | some last =>
      simp only [ha] at hadd
      have lastEq : last.val + 1 = count.val * units.val := by
        rw [hadd.2.1, hmul.2.1, hup, shape, hcount]
      have countLe : count.val ≤ maxX.val := by rwa [hcount]
      have covered : work.val ≤ count.val * units.val := by rwa [hcount]
      have maxPad : count.val * units.val < work.val + units.val := by rwa [hcount]
      simp [core.option.Option.ok_or, WP.spec_ok, lastEq, countLe, covered, maxPad]

#print axioms actual_grid_covers_active_and_idle
