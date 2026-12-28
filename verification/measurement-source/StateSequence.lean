import Fusion
import GateOrder

open Aeneas Aeneas.Std GateLoop

namespace CpuOrderedState

private theorem visited_exactly {G E B I S : Type} [DecidableEq I] [Lean.Grind.Semiring S]
    (perform : B → G → B) (project : B → (I → Bool) → S)
    (gate : G → I × Fusion.Matrix S)
    (action : ∀ s g, project (perform s g) = Fusion.applyAt (gate g).1 (gate g).2 (project s))
    (source : List G) (initial : B) :
    let out := GateOrder.visit (E := E) (fun s g => (.Ok (), perform s g)) initial source
    out.1 = .Ok () ∧ project out.2 =
      source.foldl (fun s g => Fusion.applyAt (gate g).1 (gate g).2 s) (project initial) := by
  induction source generalizing initial with
  | nil => exact ⟨rfl, rfl⟩
  | cons g rest ih =>
    dsimp only [GateOrder.visit, List.foldl_cons]
    rw [← action]
    exact ih (perform initial g)

/-- A complete successful visit lifts the leaf relation to the entire state
    sequence. Arbitrary source length; an explicit premise covers each leaf. -/
theorem actual_driver_preserves_state_sequence
    {G E B I S : Type} [DecidableEq I] [Lean.Grind.Semiring S]
    (inst : core.ops.function.FnMut B G (core.result.Result Unit E))
    (perform : B → G → B) (project : B → (I → Bool) → S)
    (gate : G → I × Fusion.Matrix S)
    (leaf : ∀ s g, inst.call_mut s g = .ok (.Ok (), perform s g))
    (action : ∀ s g, project (perform s g) = Fusion.applyAt (gate g).1 (gate g).2 (project s))
    (source : Slice G) (initial : B) :
    simulator.cpu.sequence.try_gates inst source initial ⦃ out =>
      out.1 = .Ok () ∧ project out.2 =
        source.val.foldl (fun s g => Fusion.applyAt (gate g).1 (gate g).2 s) (project initial) ⦄ := by
  apply WP.spec_mono (GateOrder.generated_gate_driver inst (fun s g => (.Ok (), perform s g))
    leaf source initial)
  rintro _ rfl
  exact visited_exactly perform project gate action source.val initial

end CpuOrderedState
