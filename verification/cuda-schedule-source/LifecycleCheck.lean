def precision : Path → Precision
  | .direct => .f32
  | .shared => .f64

theorem selected (p : Precision) (prepared : Bool) :
    precision (route p prepared) = p := by
  cases p <;> cases prepared <;> rfl

theorem request {α : Type} (b : Build) (forced : Bool) (p : Precision)
    (checks : Operation → Device → Precision → GpuChecks)
    (execute : Operation → Device → Precision → Except RuntimeStage α)
    (prepared : Bool) (x : α)
    (ok : dispatch b forced .cuda p checks execute (if prepared then .prepared else .state)
      = .ok x) :
    execute (if prepared then .prepared else .state) .cuda
      (precision (route p prepared)) = .ok x := by
  rw [selected]
  exact (dispatch_success _ x ok).2.2

def events (p : Precision) (prepared : Bool) (launches : List Nat) : List Event :=
  launches.map Event.issue ++ finish (route p prepared) prepared

theorem ordered (p : Precision) (prepared : Bool) (launches : List Nat) :
    events p prepared launches = launches.map Event.issue ++
      if prepared then [.fence] else [.fence, .real, .imag] := by
  cases p <;> cases prepared <;> rfl

theorem reduction (p : Precision) (count : Nat) :
    output (route p true) count =
      ([Event.fence, .result], count * if p = .f32 then 4 else 8) := by
  cases p <;> rfl

def run {E : Type} (perform : Nat → Event → Except E Unit) (i : Nat) :
    List Event → Except E Unit
  | [] => .ok ()
  | e :: es => match perform i e with
    | .ok () => run perform (i+1) es
    | .error err => .error err

theorem first_failure {E : Type} (perform : Nat → Event → Except E Unit)
    (before after : List Event) (bad : Event) (err : E) (i : Nat)
    (ok : run perform i before = .ok ())
    (fail : perform (i + before.length) bad = .error err) :
    run perform i (before ++ bad :: after) = .error err := by
  induction before generalizing i with
  | nil => simp [run, show perform i bad = .error err by simpa using fail]
  | cons e es ih =>
    cases h : perform i e with
    | error => simp [run, h] at ok
    | ok v =>
      cases v
      simp only [List.cons_append, run, h]
      apply ih
      · simpa [run, h] using ok
      · simpa [Nat.add_assoc, Nat.add_comm 1] using fail

def executeState (launches : List Nat)
    (perform : Device → Precision → Nat → Event → Except RuntimeStage Unit)
    (op : Operation) (d : Device) (p : Precision) : Except RuntimeStage Unit :=
  run (perform d (precision (route p (op == .prepared)))) 0
    (events p (op == .prepared) launches)

theorem public_failure (b : Build) (forced : Bool) (p : Precision)
    (checks : Operation → Device → Precision → GpuChecks)
    (perform : Device → Precision → Nat → Event → Except RuntimeStage Unit)
    (prepared : Bool) (launches : List Nat)
    (before after : List Event) (bad : Event) (stage : RuntimeStage)
    (entry : admitted b false forced .cuda p = .ok (.cuda, p))
    (valid : validateGpu (checks (if prepared then .prepared else .state) .cuda p)
      .cuda p = .ok ())
    (trace : events p prepared launches = before ++ bad :: after)
    (ok : run (perform .cuda p) 0 before = .ok ())
    (fail : perform .cuda p before.length bad = .error stage) :
    dispatch b forced .cuda p checks (executeState launches perform)
      (if prepared then .prepared else .state) = .error (failureAfterDispatch stage) := by
  have failed := first_failure (perform .cuda p) before after bad stage 0 ok (by simpa using fail)
  rw [← trace] at failed
  have mode : ((if prepared then Operation.prepared else Operation.state) == .prepared)
      = prepared := by cases prepared <;> rfl
  simp only [dispatch, DeviceAdmission.run, entry, valid, executeState, selected, mode, failed]

def dispose {E : Type} (p : Precision) (live : Bool) (perform : Nat → Event → Except E Unit) :
    Bool × Except E Unit :=
  if live then (false, run perform 0 (release (route p true))) else (false, .ok ())

theorem dispose_failure {E : Type} (p : Precision) (err : E)
    (perform : Nat → Event → Except E Unit)
    (detach : perform 0 .detach = .ok ()) (fail : perform 1 .fence = .error err) :
    (dispose p true perform).2 = .error err ∧
    dispose p (dispose p true perform).1 perform = (false, .ok ()) := by
  cases p <;> simp [dispose, release, route, run, detach, fail]

#print axioms request
#print axioms ordered
#print axioms reduction
#print axioms public_failure
#print axioms dispose_failure

end CudaLifecycle
