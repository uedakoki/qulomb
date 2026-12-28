-- Appended to the existing artifact projection after the imports.
namespace MetalFusedRoundoff
open FusedMetal.Wide GateRoundoff

-- The named proof is consumed with the actual captured atlas, not merely
-- present in the file. Both physical planes of the same scratch result
-- are required, under one observation relation to this captured row.
theorem observed_written_or_error {H E : Type} (f : Format) (len B : Nat)
    (gs : List Stage) (arity : gs.length = observedTargets)
    (distinct : (gs.map Prod.fst).Nodup)
    (uploaded : Nat → ℚ) (asPacked : Uploaded uploaded 0 gs)
    (s : State) (banks : MetalSchedule.Banks H) (launch : Except E State)
    (coeff : ∀ g ∈ gs, ∀ r t, mag (g.2 r t) B) (state : ∀ x, mag (s x) B)
    (productFits : headroom f B observedTargets) (sumFits : rowFits f B observedTargets)
    (observed : ∀ scratch, launch = .ok scratch → ∀ j < len,
      row f.round (bindAtlas observedSlots uploaded 0 gs) s j = some (scratch j)) :
    (∀ err, launch = .error err → commit banks launch = .error err) ∧
    (∀ scratch, launch = .ok scratch →
      commit banks launch = .ok ((banks.fused,banks.fused),scratch) ∧
        ∀ j < len,
          |(scratch j).1 - (forward gs s j).1| ≤ (rowSteps B observedTargets : ℚ)*f.quantum ∧
          |(scratch j).2 - (forward gs s j).2| ≤ (rowSteps B observedTargets : ℚ)*f.quantum) :=
  checked_commit f observedTargets len B observedSlots observed_slot_binding gs arity
    (by decide) distinct uploaded asPacked s banks launch coeff state productFits sumFits observed

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``observed_slot_binding, ``row_bound, ``observed_written_or_error] do
    let extra := (← Lean.collectAxioms name).filter (fun use => !allowed.contains use)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in {name}: {extra.toList}"
  Lean.logInfo "fused Metal scratch endpoint: foundation axiom allowlist checked"

-- Require the returned scratch itself, not just its bank tags. The same
-- observation and original launch error bind all parts of this endpoint.
example {H E : Type} (f : Format) (len B : Nat)
    (gs : List Stage) (arity : gs.length = observedTargets)
    (distinct : (gs.map Prod.fst).Nodup)
    (uploaded : Nat → ℚ) (asPacked : Uploaded uploaded 0 gs)
    (s : State) (banks : MetalSchedule.Banks H) (launch : Except E State)
    (coeff : ∀ g ∈ gs, ∀ r t, mag (g.2 r t) B) (state : ∀ x, mag (s x) B)
    (productFits : headroom f B observedTargets) (sumFits : rowFits f B observedTargets)
    (observed : ∀ scratch, launch = .ok scratch → ∀ j < len,
      row f.round (bindAtlas observedSlots uploaded 0 gs) s j = some (scratch j)) :
    (∀ err, launch = .error err → commit banks launch = .error err) ∧
    (∀ scratch, launch = .ok scratch →
      commit banks launch = .ok ((banks.fused,banks.fused),scratch) ∧
        ∀ j < len,
          |(scratch j).1 - (forward gs s j).1| ≤ (rowSteps B observedTargets : ℚ)*f.quantum ∧
          |(scratch j).2 - (forward gs s j).2| ≤ (rowSteps B observedTargets : ℚ)*f.quantum) :=
  observed_written_or_error f len B gs arity distinct uploaded asPacked s banks launch
    coeff state productFits sumFits observed

end MetalFusedRoundoff
