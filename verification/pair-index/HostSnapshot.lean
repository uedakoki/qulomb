namespace HostSnapshot

def copies (copy : A → Except E G) : List A → Except E (List G)
  | [] => .ok []
  | x :: xs =>
    match copy x with
    | .error e => .error e
    | .ok y =>
      match copies copy xs with
      | .error e => .error e
      | .ok ys => .ok (y :: ys)

-- The same checked capacity and scalar width apply to both planes.
-- Distinct refusals may nevertheless be observed at the two reserve sites.
def reservePlanes (wide : Bool) (length : Bool → Nat) (reserve : Bool → Nat → Except E Unit) :=
  copies (fun imag => reserve imag (length imag)) (sourceCopyOrder wide)

theorem first_plane_refusal (wide : Bool) (n : Nat) (reserve : Bool → Nat → Except E Unit)
    (first : E) (failed : reserve false n = .error first) :
    reservePlanes wide (fun _ => n) reserve = .error first := by
  cases wide <;> simp [reservePlanes, sourceCopyOrder, copies, failed]

def snapshot (copy : A → Except E G) (src : List A) : Except E (List G) :=
  copies copy (if sourceForward then src else src.reverse)

theorem source_snapshot_order (copy : A → Except E G) (src : List A) :
    snapshot copy src = copies copy src := by
  simp [snapshot, sourceForward]

theorem copies_preserve_order (copy : A → Except E G) (project : A → G) (src : List A)
    (each : ∀ x ∈ src, copy x = .ok (project x)) :
    copies copy src = .ok (src.map project) := by
  induction src with
  | nil => rfl
  | cons x xs ih =>
    have ht : ∀ y ∈ xs, copy y = .ok (project y) := by
      intro y hy
      exact each y (List.mem_cons_of_mem x hy)
    simp [copies, each x (List.mem_cons_self ..), ih ht]

theorem copies_fail_first (copy : A → Except E G) (front tail : List A)
    (project : A → G) (bad : A) (err : E) (failure : copy bad = .error err)
    (each : ∀ x ∈ front, copy x = .ok (project x)) :
    copies copy (front ++ bad :: tail) = .error err := by
  induction front with
  | nil => simp [copies, failure]
  | cons x xs ih =>
    have ht : ∀ y ∈ xs, copy y = .ok (project y) := by
      intro y hy
      exact each y (List.mem_cons_of_mem x hy)
    simp [copies, each x (List.mem_cons_self ..), ih ht]

abbrev Slot (Key Plan : Type) := Option (Key × Plan)

-- The function is one critical section; no claim about arbitrary threading,
-- allocator unwinding, fairness or a result of a later device call.
def cached [DecidableEq Key] (old : Slot Key Plan) (wanted : Key)
    (build : Unit → Except E Plan) : Slot Key Plan × Except E Plan :=
  match old with
  | some (key, plan) =>
    if key = wanted then (old, .ok plan)
    else match build () with
      | .ok new => (some (wanted, new), .ok new)
      | .error e => (if sourceClearsBeforeBuild then none else old, .error e)
  | none =>
    match build () with
    | .ok new => (some (wanted, new), .ok new)
    | .error e => (none, .error e)

theorem same_key_no_build [DecidableEq Key] (key : Key) (plan : Plan)
    (build : Unit → Except E Plan) :
    cached (some (key, plan)) key build = (some (key, plan), .ok plan) := by
  simp [cached]

theorem failed_host_build_keeps_slot [DecidableEq Key] (key wanted : Key) (old : Plan)
    (build : Unit → Except E Plan) (e : E)
    (miss : key ≠ wanted) (fail : build () = .error e) :
    cached (some (key, old)) wanted build = (some (key, old), .error e) := by
  simp [cached, miss, fail, sourceClearsBeforeBuild]

theorem successful_host_build_publishes [DecidableEq Key] (key wanted : Key) (old new : Plan)
    (build : Unit → Except E Plan)
    (miss : key ≠ wanted) (pass : build () = .ok new) :
    cached (some (key, old)) wanted build = (some (wanted, new), .ok new) := by
  simp [cached, miss, pass]

def admission : List Stage → (Stage → Except E Unit) → Except E Unit
  | [], _ => .ok ()
  | step :: rest, preflight =>
    match preflight step with
    | .error e => .error e
    | .ok () => admission rest preflight

theorem per_call_before_cache (check : Stage → Except E Unit) (e : E)
    (validCircuit : check .circuit = .ok ()) (validWidth : check .width = .ok ())
    (badInput : check .input = .error e) :
    admission sourceAdmission check = .error e := by
  simp [admission, sourceAdmission, validCircuit, validWidth, badInput]

-- Output resource/request data and the input belong to this invocation even
-- on a successful static-cache hit; later failure need not roll back the slot.
def invoke [DecidableEq Key] (preflight : Stage → Except E Unit) (old : Slot Key Plan)
    (key : Key) (build : Unit → Except E Plan) (payload : Payload)
    (run : Plan → Payload → Except E Result) : Slot Key Plan × Except E Result :=
  match admission sourceAdmission preflight with
  | .error e => (old, .error e)
  | .ok () =>
    let (new, plan) := cached old key build
    (new, match plan with | .error e => .error e | .ok p => run p payload)

theorem invalid_retains_slot [DecidableEq Key] (preflight : Stage → Except E Unit)
    (old : Slot Key Plan) (key : Key) (build : Unit → Except E Plan) (payload : Payload)
    (run : Plan → Payload → Except E Result) (err : E)
    (validCircuit : preflight .circuit = .ok ()) (validWidth : preflight .width = .ok ())
    (badInput : preflight .input = .error err) :
    invoke preflight old key build payload run = (old, .error err) := by
  simp [invoke, per_call_before_cache preflight err validCircuit validWidth badInput]

def readbackMembers (raw returned : Nat) : List Nat :=
  sourceReadbackFields.map fun isRaw => if isRaw then raw else returned

theorem readback_uses_current_sizes (raw returned : Nat) :
    readbackMembers raw returned = [raw, returned] := by
  simp [readbackMembers, sourceReadbackFields]

theorem warm_uses_this_payload [DecidableEq Key] (preflight : Stage → Except E Unit)
    (key : Key) (plan : Plan) (build : Unit → Except E Plan) (payload : Payload)
    (run : Plan → Payload → Except E Result)
    (checks : admission sourceAdmission preflight = .ok ()) :
    invoke preflight (some (key, plan)) key build payload run =
      (some (key, plan), run plan payload) := by
  simp [invoke, checks, cached]

theorem failure_after_use_keeps_completed_plan [DecidableEq Key]
    (preflight : Stage → Except E Unit) (old : Slot Key Plan) (key : Key)
    (build : Unit → Except E Plan) (payload : Payload)
    (run : Plan → Payload → Except E Result) (completed : Slot Key Plan) (plan : Plan)
    (e : E) (checks : admission sourceAdmission preflight = .ok ())
    (prepare : cached old key build = (completed, .ok plan))
    (failed : run plan payload = .error e) :
    invoke preflight old key build payload run = (completed, .error e) := by
  simp [invoke, checks, prepare, failed]

theorem source_key_coordinates :
    sourceKeyFields = ["backend", "precision", "fusion", "lowering",
      "static_capability", "output_mode", "pre_dispatch_outputs"] := by decide

#print axioms first_plane_refusal
#print axioms source_snapshot_order
#print axioms copies_preserve_order
#print axioms copies_fail_first
#print axioms same_key_no_build
#print axioms failed_host_build_keeps_slot
#print axioms successful_host_build_publishes
#print axioms per_call_before_cache
#print axioms invalid_retains_slot
#print axioms readback_uses_current_sizes
#print axioms warm_uses_this_payload
#print axioms failure_after_use_keeps_completed_plan
#print axioms source_key_coordinates
end HostSnapshot
