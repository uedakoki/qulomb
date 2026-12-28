import MetalFusedRoundoff
import MetalSchedule

namespace MetalFusedRoundoff
open FusedMetal.Wide GateRoundoff

-- Actual post-launch projection: no publication on launch error; otherwise
-- advance both handles in the same source-derived fused bank transition.
def commit {H E : Type} (banks : MetalSchedule.Banks H)
    (launch : Except E State) : Except E ((H × H) × State) :=
  launch.map fun written =>
    let next := MetalSchedule.advance (banks,banks) .fused
    ((next.1.active,next.2.active),written)

theorem checked_commit {H E : Type} (f : Format) (n len B : Nat)
    (atlas : List (List (Nat × Nat))) (sameSlots : atlas = abiAtlas n)
    (gs : List Stage) (arity : gs.length = n) (nonzero : 0 < n)
    (distinct : (gs.map Prod.fst).Nodup)
    (uploaded : Nat → ℚ) (asPacked : Uploaded uploaded 0 gs)
    (s : State) (banks : MetalSchedule.Banks H) (launch : Except E State)
    (coeff : ∀ g ∈ gs, ∀ r t, mag (g.2 r t) B) (state : ∀ x, mag (s x) B)
    (productFits : headroom f B n) (sumFits : rowFits f B n)
    (observed : ∀ scratch, launch = .ok scratch → ∀ j < len,
      row f.round (bindAtlas atlas uploaded 0 gs) s j = some (scratch j)) :
    (∀ err, launch = .error err → commit banks launch = .error err) ∧
    (∀ scratch, launch = .ok scratch →
      commit banks launch = .ok ((banks.fused,banks.fused),scratch) ∧
        ∀ j < len, close (scratch j) (forward gs s j) ((rowSteps B n : ℚ)*f.quantum)) := by
  have exactOrder : bindAtlas atlas uploaded 0 gs = gs := by
    rw [sameSlots]
    exact bind_abi_atlas uploaded gs (by omega) asPacked
  refine ⟨?_,?_⟩
  · intro err failed
    simp [commit, failed, Except.map]
  · intro scratch success
    refine ⟨?_, ?_⟩
    · rw [commit, success]
      exact congrArg (fun owners => Except.ok (owners,scratch))
        (MetalSchedule.live_owner banks .fused)
    · intro j hj
      obtain ⟨y, computed, bounded⟩ := row_bound f gs s j B
        (fun empty => by simp [empty] at arity; omega) distinct coeff state
        (by rwa [arity]) (by rwa [arity])
      have actual := observed scratch success j hj
      rw [exactOrder, computed] at actual
      rw [← Option.some.inj actual, ← arity]
      exact bounded

end MetalFusedRoundoff
