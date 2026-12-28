import Refinement
import Pair.PlanTrace

open Aeneas Aeneas.Std QulombPair PlanModel
namespace CollectBridge

def projectedNext (policy : G → Family) (source : List G) (len : Usize)
    (size : len.val = source.length) (failure : Usize → Option E) (outside : E)
    (cursor : Usize) : core.result.Result (Block G × Usize) E :=
  if inside : cursor.val < source.length then
    match failure cursor with
    | some error => .Err error
    | none =>
      let result := NativePlan.next policy source[cursor.val] (source.drop (cursor.val + 1))
      let stop := cursor.val + result.1.payload.length
      have bounded : stop ≤ source.length := (Refinement.active_segment policy source _ inside).2.1
      have fits : stop < 2 ^ UScalarTy.Usize.numBits := by
        have width : len.val < 2 ^ UScalarTy.Usize.numBits := by scalar_tac
        omega
      .Ok (result.1, Usize.ofNatCore stop fits)
  else .Err outside

theorem projected_step (policy : G → Family) (source : List G) (len : Usize)
    (size : len.val = source.length) (failure : Usize → Option E) (outside : E)
    (cursor stop : Usize) (live : cursor < len) (op : Block G)
    (ok : projectedNext policy source len size failure outside cursor = .Ok (op,stop)) :
    (cursor.val < stop.val ∧ stop.val ≤ len.val) ∧
    op.payload = (source.drop cursor.val).take (stop.val - cursor.val) := by
  have inside : cursor.val < source.length := by scalar_tac
  unfold projectedNext at ok
  simp only [inside, ↓reduceDIte] at ok
  cases decision : failure cursor with
  | some error => simp [decision] at ok
  | none =>
    simp only [decision, core.result.Result.Ok.injEq, Prod.mk.injEq] at ok
    obtain ⟨rfl, rfl⟩ := ok
    rw [Usize.ofNatCore_val_eq]
    have h := Refinement.active_segment policy source cursor.val inside
    exact ⟨⟨h.1, by simpa [size] using h.2.1⟩, h.2.2.1⟩

-- The real translated collector is reused, not silently replaced by a
-- second copy. The next-step callback equality is the separate source
-- projection boundary; allocator errors may still be returned unchanged.
theorem rust_collect_and_projected_next {G E F : Type}
    (inst : core.ops.function.Fn F Usize (core.result.Result (Block G × Usize) E))
    (callback : F) (policy : G → Family) (source : List G) (len : Usize)
    (size : len.val = source.length) (failure : Usize → Option E) (outside : E)
    (attached : ∀ i < len,
      inst.call callback i = .ok (projectedNext policy source len size failure outside i))
    (ops : alloc.vec.Vec (Block G)) (empty : ops.val = []) :
    simulator.fusion.planner.order.collect inst ops len callback ⦃ r =>
      ∀ result, r = .Ok result → result.val.flatMap Block.payload = source ⦄ := by
  apply CpuPlanTrace.actual_success_preserves_input_trace inst callback len
    (projectedNext policy source len size failure outside) _ attached source size Block.payload
    _ ops empty
  · intro i live op next eq
    exact (projected_step policy source len size failure outside i next live op eq).1
  · intro i live op next eq
    exact (projected_step policy source len size failure outside i next live op eq).2

end CollectBridge
