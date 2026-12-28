import NativePlan
import Pair.PlanOrder

namespace CpuLoweringCount
open PlanModel CpuPlannerRefinement

/-- One successful pass of the source's upfront checked additions. It
    deliberately ends before capacity times element size and allocation. -/
def checkedSlots (max : Nat) : Nat → List Nat → Option Nat
  | subtotal, [] => some subtotal
  | subtotal, width :: tail =>
    if subtotal + width ≤ max then checkedSlots max (subtotal + width) tail else none

private theorem checkedSlots_fits (max subtotal : Nat) (slots : List Nat)
    (fits : subtotal + slots.sum ≤ max) :
    checkedSlots max subtotal slots = some (subtotal + slots.sum) := by
  induction slots generalizing subtotal with
  | nil => simp [checkedSlots]
  | cons n ns ih =>
    simp only [List.sum_cons] at fits ⊢
    have next : subtotal + n ≤ max := by omega
    rw [checkedSlots, ite_eq_left next, ih (subtotal + n) (by omega)]
    simp only [Nat.add_assoc]

/-- First-seen insertion does not invent a target per input beyond one. -/
private theorem firstSeen_size [DecidableEq T] (input known : List T) :
    (input.foldl insertFirst known).length ≤ known.length + input.length := by
  induction input generalizing known with
  | nil => simp
  | cons target rest ih =>
    have one : (insertFirst known target).length ≤ known.length + 1 := by
      by_cases seen : target ∈ known <;> simp [insertFirst, seen]
    have total := ih (insertFirst known target)
    simp only [List.foldl_cons, List.length_cons]
    omega

def slotsFor (f64 : Bool) (targetOf : G → T) [DecidableEq T] (b : Block G) : Nat :=
    NativePlan.cpuSlots f64 b.kind b.payload.length
      ((b.payload.map targetOf).foldl insertFirst []).length

theorem target_cardinality_in_both_precisions (targetOf : G → T) [DecidableEq T] (gs : List G) :
    slotsFor false targetOf ⟨.fused, gs⟩ = ((gs.map targetOf).foldl insertFirst []).length ∧
      slotsFor true targetOf ⟨.fused, gs⟩ = gs.length := by
  constructor <;> rfl

private theorem block_slots_le (f64 : Bool) (targetOf : G → T) [DecidableEq T]
    (b : Block G) (nonempty : b.payload ≠ []) :
    slotsFor f64 targetOf b ≤ b.payload.length := by
  have targets : ((b.payload.map targetOf).foldl insertFirst []).length ≤ b.payload.length := by
    simpa using firstSeen_size (b.payload.map targetOf) []
  have positive := List.length_pos_iff.mpr nonempty
  cases kind : b.kind <;> cases f64 <;>
    simp [slotsFor, NativePlan.cpuSlots, kind, targets] <;> omega

private theorem total_slots_le (f64 : Bool) (targetOf : G → T) [DecidableEq T]
    (parts : List (Block G)) (live : ∀ b ∈ parts, b.payload ≠ []) :
    (parts.map (slotsFor f64 targetOf)).sum ≤ (parts.flatMap Block.payload).length := by
  induction parts with
  | nil => simp
  | cons b bs ih =>
    simp only [List.map_cons, List.sum_cons, List.flatMap_cons, List.length_append]
    exact Nat.add_le_add (block_slots_le f64 targetOf b (live b (by simp)))
      (ih (fun t member => live t (by simp [member])))

/-- Feed this with the successful collector's source partition, plus the
    nonempty accepted block and first-seen payload obligation. This proves
    checked-add can complete, not that the outer or f32 allocator succeeds. -/
theorem accepted_source_count_fits (f64 : Bool) (targetOf : G → T) [DecidableEq T]
    (parts : List (Block G)) (source : List G) (max : Nat)
    (partition : parts.flatMap Block.payload = source)
    (live : ∀ b ∈ parts, b.payload ≠ []) (word : source.length ≤ max) :
    let slots := parts.map (slotsFor f64 targetOf)
    slots.sum ≤ source.length ∧ checkedSlots max 0 slots = some slots.sum := by
  have bound := total_slots_le f64 targetOf parts live
  rw [partition] at bound
  exact ⟨bound, by simpa using checkedSlots_fits max 0 _ (by simpa using bound.trans word)⟩

#print axioms target_cardinality_in_both_precisions
#print axioms accepted_source_count_fits
end CpuLoweringCount
