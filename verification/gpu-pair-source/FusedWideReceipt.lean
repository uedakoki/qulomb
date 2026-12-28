
namespace FusedMetal.Wide

theorem observed_acts_in_sequence (gs : List Stage) (arity : gs.length = observedTargets)
    (unique : (gs.map Prod.fst).Nodup) (uploaded : Nat → Rat)
    (binds : Uploaded uploaded 0 gs) (s : State) (j : Nat) :
    modeledLoop (bindAtlas observedSlots uploaded 0 gs) s j = forward gs s j :=
  atlas_loop_matches observedSlots observedTargets observed_slot_binding gs arity unique uploaded binds s j

theorem observed_index_bounds {n block lane : Nat} (qs : List Nat)
    (width : n ≤ 31) (blockBound : (block + 1) * observedLanes ≤ 2^32) (laneBound : lane < observedLanes)
    (active : block * observedLanes + lane < 2^n) (admitted : ∀ q ∈ qs, q < n)
    (c : Nat) (arity : qs.length = observedTargets) (inLoop : c < 2^observedTargets) :
    let j := CapturedU32.u32 (CapturedU32.u32 (block * observedLanes) + lane)
    let i := neighbor qs j c
    j = block * observedLanes + lane ∧ i < 2^n ∧ CapturedU32.u32 i = i ∧
      4 * i + 4 ≤ 4 * 2^n ∧ c < 16 := by
  have atMost : qs.length ≤ 4 := by rw [arity]; decide
  apply machine_bounds qs width blockBound laneBound active admitted c atMost
  simpa [arity] using inLoop

theorem observed_grid_covered_once {j count groups : Nat}
    (active : j < count) (capacity : count ≤ groups * observedLanes) :
    ∃ b < groups, ∃ l < observedLanes, b * observedLanes + l = j ∧
      ∀ b' l', l' < observedLanes → b' * observedLanes + l' = j → b' = b ∧ l' = l := by
  obtain ⟨b, hb, l, hl, eq⟩ := linear_grid_covers (by decide) active capacity
  exact ⟨b, hb, l, hl, eq,
    fun _ _ lt eq' => linear_grid_unique (by decide) lt hl (eq'.trans eq.symm)⟩

theorem observed_combination_unique {j c d : Nat} (qs : List Nat)
    (arity : qs.length = observedTargets) (unique : qs.Nodup)
    (hc : c < 2^observedTargets) (hd : d < 2^observedTargets)
    (same : neighbor qs j c = neighbor qs j d) : c = d :=
  no_duplicate_input qs unique (by simpa [arity] using hc) (by simpa [arity] using hd) same

/-- info: 'FusedMetal.Wide.observed_acts_in_sequence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms observed_acts_in_sequence
/-- info: 'FusedMetal.Wide.observed_index_bounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms observed_index_bounds
end FusedMetal.Wide
