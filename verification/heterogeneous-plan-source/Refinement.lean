import NativePlan
open PlanModel

namespace Refinement

theorem diagonal_member (policy : G → Family) (g : G) :
    NativePlan.diagonal (policy g) = membership policy .diagonal g := by
  unfold membership
  cases policy g with
  | eligible supported => cases supported <;> decide
  | outOfInventory => decide
  | notDiagonal single => cases single <;> decide

theorem next_matches_contract (policy : G → Family) (g : G) (tail : List G) :
    NativePlan.next policy g tail = PlanModel.next policy g tail := by
  simp only [NativePlan.next, PlanModel.next, diagonal_member]
  cases contract (policy g) <;> simp only [Nat.reduceSub, List.drop_zero]

theorem source_cursor_contract (policy : G → Family) (g : G) (tail : List G) :
    let result := NativePlan.next policy g tail
    result.1.payload ≠ [] ∧
    result.1.payload ++ result.2 = g :: tail ∧
    result.2.length < (g :: tail).length := by
  simp only [next_matches_contract]
  exact ⟨next_nonempty policy g tail, next_partition policy g tail,
    next_decreases policy g tail⟩

theorem does_not_cross_boundary (policy : G → Family) (g : G) (tail : List G)
    (kind : Kind) (selected : contract (policy g) = kind)
    (run : kind = .diagonal ∨ kind = .fused) :
    let step := NativePlan.next policy g tail
    (∀ x ∈ step.1.payload, membership policy kind x = true) ∧
    ∀ x rest, step.2 = x :: rest → membership policy kind x = false := by
  simp only [next_matches_contract, PlanModel.next, selected]
  rcases run with rfl | rfl
  all_goals
    refine ⟨?_, fun x rest cut => stops_before_barrier cut⟩
    intro x h
    rcases List.mem_cons.mp h with rfl | fromTail
    · simp [membership, selected]
    · exact covers_run fromTail

-- Index form expected by the previously checked physical Rust collect loop.
theorem active_segment (policy : G → Family) (source : List G)
    (cursor : Nat) (inside : cursor < source.length) :
    let step := NativePlan.next policy source[cursor] (source.drop (cursor + 1))
    let stop := cursor + step.1.payload.length
    cursor < stop ∧ stop ≤ source.length ∧
    step.1.payload = (source.drop cursor).take (stop - cursor) ∧
    step.2 = source.drop stop := by
  dsimp
  let step := NativePlan.next policy source[cursor] (source.drop (cursor + 1))
  have shape := (source_cursor_contract policy source[cursor] (source.drop (cursor + 1))).2.1
  change step.1.payload ++ step.2 = _ at shape
  rw [← List.drop_eq_getElem_cons inside] at shape
  have count := congrArg List.length shape
  have progress := List.length_pos_iff.mpr
    (source_cursor_contract policy source[cursor] (source.drop (cursor + 1))).1
  change 0 < step.1.payload.length at progress
  simp only [List.length_append, List.length_drop] at count
  change cursor < cursor + step.1.payload.length ∧
    cursor + step.1.payload.length ≤ source.length ∧ _ ∧ _
  refine ⟨by omega, by omega, ?_, ?_⟩
  · change step.1.payload =
      (source.drop cursor).take (cursor + step.1.payload.length - cursor)
    simp only [Nat.add_sub_cancel_left]
    rw [← shape, List.take_left]
  · change step.2 = source.drop (cursor + step.1.payload.length)
    rw [← List.drop_drop, ← shape, List.drop_left]

def collect (policy : G → Family) : List G → List (Block G)
  | [] => []
  | g :: gs =>
    let step := NativePlan.next policy g gs
    step.1 :: collect policy step.2
termination_by source => source.length
decreasing_by exact (source_cursor_contract policy g gs).2.2

theorem collected (policy : G → Family) (source : List G) :
    collect policy source = plan policy source := by
  cases source with
  | nil => simp [collect, plan]
  | cons g gs =>
    rw [collect, plan]
    simp only [next_matches_contract]
    rw [collected policy (next policy g gs).2]
termination_by source.length
decreasing_by exact next_decreases policy g gs

-- This accessor is used by the f32 assembler as well as f64 expansion.
theorem fused_payload_reaches_lowering (gates : List G) : NativePlan.fusedSource gates = gates := rfl

theorem f64_exec_source_order (gates : List G) : NativePlan.f64Expansion gates = gates := rfl

theorem first_failure (check : Preflight → Option E) :
    firstError check NativePlan.preflight = firstError check requirements := rfl

theorem optimized_terminal_state (policy : G → Family) (gates : List G)
    (act : S → G → S) (dispatch : S → Block G → S)
    (perBlock : ∀ b s, dispatch s b = exactAction act b.payload s) (initial : S) :
    (collect policy gates).foldl dispatch initial = exactAction act gates initial := by
  rw [collected, compose _ _ _ perBlock, source_order]

-- On has one error certificate per realized block; Off one per primitive.
-- Their sums need not agree, even when the ideal terminal states do.
theorem bounds_by_route (policy : G → Family) (gates : List G)
    (act rawOff : S → G → S) (rawOn : S → Block G → S)
    (dist : S → S → Rat) (triangle : ∀ a b c, dist a c ≤ dist a b + dist b c)
    (blockBudget : Block G → Rat) (gateBudget : G → Rat)
    (contractOn : ∀ (b : Block G) a c,
      dist (exactAction act b.payload a) (exactAction act b.payload c) ≤ dist a c)
    (contractOff : ∀ g a c, dist (act a g) (act c g) ≤ dist a c)
    (roundOn : ∀ b a, dist (rawOn a b) (exactAction act b.payload a) ≤ blockBudget b)
    (roundOff : ∀ g a, dist (rawOff a g) (act a g) ≤ gateBudget g)
    (initial : S) :
    let blocks := collect policy gates
    let finish := exactAction act gates initial
    (dist (blocks.foldl rawOn initial) finish ≤ dist initial initial + (blocks.map blockBudget).sum) ∧
    (dist (gates.foldl rawOff initial) finish ≤ dist initial initial + (gates.map gateBudget).sum) := by
  dsimp
  have on := sum_error dist triangle
    (fun b s => exactAction act b.payload s) (fun b s => rawOn s b)
    blockBudget contractOn roundOn (collect policy gates) initial initial
  have off := sum_error dist triangle (fun g s => act s g) (fun g s => rawOff s g)
    gateBudget contractOff roundOff gates initial initial
  exact ⟨by simpa only [optimized_terminal_state policy gates act _ (fun _ _ => rfl)] using on, off⟩

end Refinement
