import DeviceCircuit
import Mixed
import MixedOrigin

namespace CircuitCall
open PlanModel CircuitOrderSpec

-- No host read is performed in the discard branch. The value offered to
-- sync/read is the pair selected by the final successful bank transition.
open CudaMixed CudaSchedule in
theorem cuda_return (n : Nat) (check : Command → Except E Unit)
    (sync read : State → Except E Unit) (fused : Bool)
    (initial : Banks State) (commands : List Command) :
    let raw := (run (nativeApply n check) initial (sourceCommands fused commands)).map Banks.current
    let spec := executeChecked (CudaMixed.apply n check) commands initial.current
    raw = spec ∧ sourceDiscard raw = spec.map (fun _ => ()) ∧
      sourceReturn n check sync read fused initial commands =
        (spec.bind fun s => (sync s).bind fun _ => (read s).map fun _ => s) := by
  intro raw spec
  have serial (s : State) (gs : List Command) :
      ideal (CudaMixed.apply n check) s gs = executeChecked (CudaMixed.apply n check) gs s := by
    induction gs generalizing s with
    | nil => rfl
    | cons g gs ih =>
      simp only [ideal, executeChecked, List.foldlM_cons, ih]
      rfl
  have order : (commands.map independent).map gateOf = commands := by
    induction commands with
    | nil => rfl
    | cons c cs ih => cases c <;> simp [independent, gateOf, ih]
  have same : raw = spec := by
    unfold raw spec
    rw [CudaMixed.source_order, native_matches, terminal, order, serial]
  refine ⟨same, by rw [same]; rfl, ?_⟩
  rw [circuit_return, serial]
  rfl

-- Successful transfers expose the two planes of the requested bank.
-- The public allocation and error translation belong to the host.
open CudaMixed CudaSchedule in
theorem cuda_public {E F : Type} (n width : Nat) (check : Command → Except E Unit)
    (sync : State → Except E Unit) (read : State → Except E (List Rat × List Rat))
    (fused : Bool) (initial : Banks State) (commands : List Command)
    (reserve : Nat → Except E Unit) (translate : E → F)
    (transfer : ∀ s data, read s = .ok data →
      data.1.length = 2^n ∧ data.2.length = 2^n ∧
      ∀ i, i < 2^n → ∀ (r : i < data.1.length) (j : i < data.2.length),
        (data.1[i]'r, data.2[i]'j) = s i) :
    let raw := (run (nativeApply n check) initial (sourceCommands fused commands)).map Banks.current
    let fetched := raw.bind fun s => (sync s).bind fun _ => read s
    let completed := sourceReturn n check sync (fun s => (read s).map fun _ => ())
      fused initial commands
    Outcome (fun rows s => rows.length = 2^n ∧
      ∀ i, i < 2^n → ∃ z, rows[i]? = some z ∧ z = s i)
      (RawPublication.sourcePublish (.ok ()) (fun _ => fetched) reserve width translate)
      ((completed.bind fun s => (reserve (2^n * width)).map fun _ => s).mapError translate) := by
  intro raw fetched completed
  apply publish (2^n) width (fun (s : State) i z => z = s i)
  obtain ⟨same, _, returned⟩ := cuda_return n check sync (fun s => (read s).map fun _ => ())
    fused initial commands
  unfold fetched raw completed
  rw [same, returned]
  cases executeChecked (CudaMixed.apply n check) commands initial.current with
  | error e => exact .failed e
  | ok s =>
    simp only [Except.bind]
    cases sync s with
    | error e => exact .failed e
    | ok =>
      cases h : read s with
      | error e => exact .failed e
      | ok data => exact .returned (transfer s data h)

open MetalOrigin MetalSchedule in
private theorem metal_steps (encode : G → D) (call : Call G D V H E)
    (blocks : List (Block G)) (s : Live V H) :
    tryStages s (routed encode call blocks) =
      executeChecked (fun a b => launch call b (command encode b) a) blocks s := by
  rw [routed_origin]
  induction blocks generalizing s with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.map_cons, tryStages, ih, executeChecked, List.foldlM_cons]
    rfl

-- The local law is needed only for the reached block and its selected
-- command. A failed launch needs no submission trace or readable buffers.
open MetalOrigin MetalSchedule in
theorem metal_return {T : Type} (policy : G → Family) (payload : CpuRaw.Payload)
    (live : payload ≠ .empty) (program : List G) (encode : G → D)
    (call : Call G D (List A × List A) H E) (input : Live (List A × List A) H)
    (gate : T → G → Except E T) (initial : T)
    (size : Nat) (coordinate : List G → T → Nat → A × A → Prop)
    (read : H → H → (List A × List A) → Except E (List A × List A))
    (start : observed size coordinate [] input.value initial)
    (step : ∀ left b right, route policy program payload = left ++ b :: right →
      ∀ s t, observed size coordinate (left.flatMap Block.payload) s.value t →
        Outcome (fun next u => observed size coordinate
          (left.flatMap Block.payload ++ b.payload) next.value u)
          (launch call b (command encode b) s) (executeChecked gate b.payload t))
    (transfer : ∀ re im data out, read re im data = .ok out → out = data) :
    let raw := tryStages input (routed encode call (route policy program payload))
    let spec := executeChecked gate program initial
    sourceDiscard raw = spec.map (fun _ => ()) ∧
    match raw with
    | .error e => spec = .error e ∧ raw.bind (MetalOrigin.publish read) = .error e
    | .ok s => ∃ t, spec = .ok t ∧
        match read s.owners.1.active s.owners.2.active s.value with
        | .error e => raw.bind (MetalOrigin.publish read) = .error e
        | .ok _ => ∃ rows, raw.bind (MetalOrigin.publish read) = .ok rows ∧
            rows.length = size ∧ ∀ i, i < size → ∃ z, rows[i]? = some z ∧ coordinate program t i z := by
  intro raw spec
  have result : Outcome (fun s t => observed size coordinate program s.value t) raw spec := by
    unfold raw
    rw [metal_steps]
    exact planned policy program payload live _ gate
      (fun gs (s : Live (List A × List A) H) t => observed size coordinate gs s.value t)
      input initial start step
  refine ⟨discard result, ?_⟩
  generalize raw = actual at result ⊢
  generalize spec = expected at result ⊢
  cases result with
  | failed e => exact ⟨rfl, rfl⟩
  | @returned s t ok =>
    refine ⟨t, rfl, ?_⟩
    cases h : read s.owners.1.active s.owners.2.active s.value with
    | error e => simp [MetalOrigin.publish, h, Except.bind, Except.map]
    | ok data =>
      obtain rfl := transfer _ _ _ _ h
      obtain ⟨hr, hi, point⟩ := ok
      refine ⟨s.value.1.zip s.value.2, ?_, by simp [hr, hi], ?_⟩
      · simp [MetalOrigin.publish, h, Except.bind, Except.map]
      · intro i inside
        exact ⟨_, published_basis _ _ size hr hi i inside, point i inside _ _⟩

#print axioms cuda_return
#print axioms cuda_public
#print axioms metal_return
end CircuitCall
