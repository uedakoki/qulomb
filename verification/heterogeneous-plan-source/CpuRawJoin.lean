import CpuOutcomeHost
import CpuRaw

namespace CpuRaw

-- The cached static plan supplies a mode only. All mutable/raw inputs, checks
-- and output state belong to this request, even after an earlier warm call.
theorem warm_cpu_raw_refines [DecidableEq K]
    (admit : HostSnapshot.Stage → Except E Unit) (key : K) (backend : Backend)
    (build : Unit → Except E Backend) (payload : I)
    (makeState : I → InitialInput → S) (checks : I → Stage → Except E Unit)
    (precision : S → Precision) (kernel : Precision → Payload → S → Except E S)
    (invalid : E) (passes : HostSnapshot.admission HostSnapshot.sourceAdmission admit = .ok ()) :
    HostSnapshot.invoke admit (some (key, backend)) key build payload
      (fun b i => sourceRun b (checks i) (makeState i) precision kernel invalid) =
      (some (key, backend),
        run contractRoute [.resource, .width, .input] .invocation backend (checks payload)
          (makeState payload) precision kernel invalid) := by
  rw [HostSnapshot.warm_uses_this_payload _ _ _ _ _ _ passes, cpu_raw_refines]

-- The cache stores the copied gates and their lowering, never the caller's
-- planes. The reached kernel and allocator remain explicit effects.
theorem current_request_publication {K G O A E F : Type} [DecidableEq K]
    (key : K) (original : List G) (copy : G → Except E G)
    (copied : ∀ g ∈ original, copy g = .ok g)
    (lower : List G → Except E O) (owner : O) (built : lower original = .ok owner)
    (backend : Backend) (p : Precision) (prior now : List A × List A)
    (admit : Precision → List A × List A → HostSnapshot.Stage → Except E Unit)
    (coldOK : HostSnapshot.admission HostSnapshot.sourceAdmission (admit p prior) = .ok ())
    (warmOK : HostSnapshot.admission HostSnapshot.sourceAdmission (admit p now) = .ok ())
    (resource widthCheck : Precision → List A × List A → Except E Unit)
    (allocate : Precision → Bool → Nat → Except E Unit)
    (zero : List A × List A)
    (kernel : List G → O → Precision → Payload → List A × List A → Except E (List A × List A))
    (invalid : E) (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    let build := fun (_ : Unit) => (HostSnapshot.snapshot copy original).bind fun gates =>
      (lower gates).map fun ops => (gates, ops)
    let wide := match p with | .f32 => false | .f64 => true
    let start := fun input (which : InitialInput) =>
      match which with
      | .invocation => HostSnapshot.sourceOwnedPlanes wide input
      | .zero => zero
    let checks := fun (input : List A × List A) (stage : Stage) =>
      match stage with
      | .resource => resource p input
      | .width => widthCheck p input
      | .input =>
        (HostSnapshot.reservePlanes wide (fun im => if im then input.2.length else input.1.length)
          (allocate p)).map (fun _ => ())
    let execute := fun (plan : List G × O) input =>
      sourceRun backend (checks input) (start input) (fun _ => p)
        (kernel plan.1 plan.2) invalid
    let cold := HostSnapshot.invoke (admit p prior) none key build prior execute
    let warm := HostSnapshot.invoke (admit p now) cold.1 key build now execute
    let expected := fun (input : List A × List A) =>
      run contractRoute [.resource, .width, .input] .invocation backend
        (fun stage => match stage with
          | .resource => resource p input
          | .width => widthCheck p input
          | .input => (allocate p false input.1.length).bind fun _ => allocate p true input.2.length)
        (fun _ => input) (fun _ => p) (kernel original owner) invalid
    cold = (some (key, original, owner), expected prior) ∧ warm = (cold.1, expected now) ∧
      RawPublication.sourcePublish (.ok ()) (fun _ => warm.2) reserve width translate =
        match expected now with
        | .error first => .error (translate first)
        | .ok (re, im) =>
          ((reserve (re.length * width)).mapError translate).map (fun _ => re.zip im) := by
  intro build wide start checks execute cold warm expected
  have snapshot : HostSnapshot.snapshot copy original = .ok original := by
    rw [HostSnapshot.source_snapshot_order, HostSnapshot.copies_preserve_order copy id original copied]
    simp
  have executed (input : List A × List A) : execute (original, owner) input = expected input := by
    have started : start input .invocation = input := by
      cases p <;> rfl
    unfold execute expected
    rw [cpu_raw_refines]
    unfold run
    rw [started]
    congr 1
    congr 1
    funext stage
    cases stage with
    | resource | width => rfl
    | input =>
      cases hr : allocate p false input.1.length <;> cases hi : allocate p true input.2.length <;>
        simp [checks, HostSnapshot.reservePlanes, HostSnapshot.sourceCopyOrder, HostSnapshot.copies,
          hr, hi, Except.map, Except.bind]
  have saved : cold = (some (key, original, owner), expected prior) := by
    simp [cold, HostSnapshot.invoke, coldOK, HostSnapshot.cached, build, snapshot, built,
      Except.bind, Except.map, executed]
  have used : warm = (cold.1, expected now) := by
    unfold warm
    rw [saved, HostSnapshot.warm_uses_this_payload _ _ _ _ _ _ warmOK, executed]
  refine ⟨saved, used, ?_⟩
  rw [used]
  cases expected now with
  | error e => rfl
  | ok planes =>
    obtain ⟨re, im⟩ := planes
    cases h : reserve (re.length * width) <;>
      simp [RawPublication.sourcePublish, h, HostStateNumbers.sourceAmp, Except.mapError,
        Except.map, List.zip_eq_zipWith]

#print axioms current_request_publication
#print axioms warm_cpu_raw_refines
end CpuRaw
