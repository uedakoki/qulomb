import CircuitCall
import DeviceEndpoints

namespace CircuitCall
open HostSnapshot CircuitOrderSpec PlanModel

-- Independent short-circuit specification, without accumulating a list of units.
private theorem stages (check : D → Except E Unit) (steps : List D) :
    (copies check steps).map (fun _ => ()) =
      executeChecked (fun _ d => check d) steps () := by
  induction steps with
  | nil => rfl
  | cons d ds ih =>
    cases h : check d with
    | error => simp [copies, h, Except.map, executeChecked, Bind.bind, Except.bind]
    | ok =>
      rw [copies, h]
      simp only [executeChecked, List.foldlM_cons, h, Bind.bind, Except.bind] at ih ⊢
      rw [← ih]
      cases copies check ds <;> rfl

-- Intermediate planes are logical observations of the current device
-- buffers. Only publish allocates a host result.
def observed (size : Nat) (coordinate : List G → T → Nat → A × A → Prop)
    (consumed : List G) (s : List A × List A) (t : T) : Prop :=
  s.1.length = size ∧ s.2.length = size ∧
    ∀ i, i < size → ∀ (r : i < s.1.length) (j : i < s.2.length),
      coordinate consumed t i (s.1[i]'r, s.2[i]'j)

-- The plan itself selects both the requests and the block sequence.
-- Only a reached plan and successful device checks incur gate obligations.
theorem device_call {K P I D G E F A T : Type} [DecidableEq K]
    (pre : Stage → Except E Unit) (old : Slot K P) (key : K)
    (build : Unit → Except E P) (current : I) (steps : List D)
    (check : P → I → D → Except E Unit)
    (policy : P → G → Family) (payload : P → CpuRaw.Payload) (program : List G)
    (input : I → List A × List A) (ideal : I → T)
    (dispatch : P → I → List A × List A → Block G → Except E (List A × List A))
    (gate : T → G → Except E T)
    (size width : Nat) (coordinate : List G → T → Nat → A × A → Prop)
    (reserve : Nat → Except E Unit) (translate : E → F)
    (laws : ∀ p, admission sourceAdmission pre = .ok () →
      (cached old key build).2 = .ok p →
      executeChecked (fun _ d => check p current d) steps () = .ok () →
      payload p ≠ .empty ∧ observed size coordinate [] (input current) (ideal current) ∧
      ∀ left b right, route (policy p) program (payload p) = left ++ b :: right →
        ∀ s t, observed size coordinate (left.flatMap Block.payload) s t →
          Outcome (observed size coordinate (left.flatMap Block.payload ++ b.payload))
            (dispatch p current s b) (executeChecked gate b.payload t)) :
    let run := fun p i => executeChecked (dispatch p i)
      (route (policy p) program (payload p)) (input i)
    let spec := (admission sourceAdmission pre).bind fun _ =>
      (cached old key build).2.bind fun p =>
        (executeChecked (fun _ d => check p current d) steps ()).bind fun _ =>
          executeChecked gate program (ideal current)
    Outcome (fun result t => result.length = size ∧
      ∀ i, i < size → ∃ value, result[i]? = some value ∧ coordinate program t i value)
      (DeviceResources.publish pre old key build current steps check run reserve width translate)
      ((spec.bind fun t => (reserve (size * width)).map fun _ => t).mapError translate) ∧
    sourceDiscard (HostSnapshot.invoke pre old key build current
      (DeviceResources.dispatch steps check run)).2 = spec.map (fun _ => ()) := by
  intro run spec
  have raw : Outcome (observed size coordinate program) (HostSnapshot.invoke pre old key build current
      (DeviceResources.dispatch steps check run)).2 spec := by
    unfold spec HostSnapshot.invoke
    cases a : admission sourceAdmission pre with
    | error e => exact .failed e
    | ok =>
      simp only [Except.bind]
      cases c : (cached old key build).2 with
      | error e => exact .failed e
      | ok p =>
        simp only [DeviceResources.dispatch]
        have same := stages (check p current) steps
        cases z : copies (check p current) steps with
        | error e =>
          rw [← same, z]
          exact .failed e
        | ok xs =>
          have passed : executeChecked (fun _ d => check p current d) steps () = .ok () := by
            rw [← same, z]; rfl
          rw [passed]
          obtain ⟨live, start, localLaw⟩ := laws p a c passed
          exact planned (policy p) program (payload p) live (dispatch p current) gate
            (observed size coordinate) _ _ start localLaw
  refine ⟨?_, discard raw⟩
  apply publish (raw := (HostSnapshot.invoke pre old key build current
    (DeviceResources.dispatch steps check run)).2) size width (coordinate program) reserve translate
  generalize (HostSnapshot.invoke pre old key build current
    (DeviceResources.dispatch steps check run)).2 = actual at raw ⊢
  generalize spec = expected at raw ⊢
  cases raw with
  | failed e => exact .failed e
  | returned h => exact .returned h

#print axioms device_call
end CircuitCall
