namespace BuilderMethods
open MetalEntry GateCache.BuilderLifecycle

-- Payloads at the boundary after Python normalization and native admission.
inductive Method where
  | named (q : Nat) (k : Named)
  | global (phi : Rat)
  | cnot (c q : Nat)
  | cz (c q : Nat)
  | swap (a b : Nat)
  | toffoli (a b q : Nat)
  | pauli (qs : List Nat) (labels : List String) (angle : Option Rat)
  | dense (wide : Bool) (qs : List Nat) (cells : List (Rat × Rat))

-- The non-named constructors have straight-line forwarding checked at extraction.
def forward : Method → Method
  | .named q k => .named q (NativeCall.fromMethod k)
  | m => m

theorem payload (m : Method) : forward m = m := by
  cases m with
  | named q k => cases k <;> rfl
  | _ => rfl

theorem coefficients_preserved (k : Named) (round : Rat → Rat)
    (trig : Rat → Rat × Rat) (h : Rat) :
    coefficients round trig h (NativeCall.fromMethod k) = coefficients round trig h k ∧
    eligible (NativeCall.fromMethod k) = eligible k := by
  cases k <;> exact ⟨rfl, rfl⟩

variable {E S : Type}

theorem reject (p : AppendEffects Method E) (m : Method) (prior : List Method) (e : E)
    (failed : admit p m prior = .error e) :
    push p (forward m) prior = (.error e, prior) := by
  rw [payload, append_commits_once_or_preserves_prefix, expectedPush, failed]

def appendChecked (p : AppendEffects Method E) (prior : List Method) (m : Method) :
    Except E (List Method) :=
  let result := push p (forward m) prior
  result.1.map fun _ => result.2

theorem first_rejection (p : AppendEffects Method E) (prior accepted live rest : List Method)
    (m : Method) (e : E)
    (passed : CircuitOrderSpec.executeChecked (appendChecked p) accepted prior = .ok live)
    (failed : admit p m live = .error e) :
    CircuitOrderSpec.executeChecked (appendChecked p) (accepted ++ m :: rest) prior = .error e ∧
    (push p (forward m) live).2 = live := by
  have refused := reject p m live e failed
  refine ⟨CircuitOrderSpec.checked_first_error _ accepted rest m prior live e passed ?_, ?_⟩
  · simp [appendChecked, refused, Except.map]
  · rw [refused]

theorem snapshot (p : AppendEffects Method E) (m : Method) (prior : List Method)
    (prepare : List Method → Except E Unit) (copy : Method → Except E Method)
    (accepted : admit p m prior = .ok ())
    (ready : prepare (prior ++ [m]) = .ok ())
    (same : ∀ g ∈ prior ++ [m], copy g = .ok g)
    (step : S → Method → S) (initial : S) :
    let appended := push p (forward m) prior
    appended.1 = .ok () ∧
    build prepare copy appended.2 = .ok (prior ++ [m]) ∧
    CircuitOrderSpec.execute step (NativeBuilderLifecycle.nativeWalk appended.2) initial =
      step (CircuitOrderSpec.execute step prior initial) m := by
  rw [payload, append_commits_once_or_preserves_prefix, expectedPush, accepted]
  refine ⟨rfl, built_keeps_owned_program prepare copy _ ready same, ?_⟩
  simp [NativeBuilderLifecycle.nativeWalk, CircuitOrderSpec.execute_fold]

theorem planned_snapshot (p : AppendEffects Method E) (m : Method) (prior : List Method)
    (prepare : List Method → Except E Unit) (copy : Method → Except E Method)
    (accepted : admit p m prior = .ok ()) (ready : prepare (prior ++ [m]) = .ok ())
    (same : ∀ g ∈ prior ++ [m], copy g = .ok g)
    (policy : Method → PlanModel.Family)
    (step : S → Method → S) (dispatch : S → PlanModel.Block Method → S)
    (perBlock : ∀ b s, dispatch s b = PlanModel.exactAction step b.payload s)
    (initial : S) :
    (build prepare copy (push p (forward m) prior).2).map
        (fun gates => (Refinement.collect policy gates).foldl dispatch initial) =
      .ok (step (CircuitOrderSpec.execute step prior initial) m) := by
  have built := (snapshot p m prior prepare copy accepted ready same step initial).2.1
  rw [built]
  simp [Except.map, Refinement.optimized_terminal_state policy _ step dispatch perBlock,
    PlanModel.exactAction, CircuitOrderSpec.execute_fold]

theorem first_error (step : S → Method → Except E S) (prior rest : List Method)
    (m : Method) (initial current : S) (e : E)
    (passed : CircuitOrderSpec.executeChecked step prior initial = .ok current)
    (failed : step current m = .error e) :
    CircuitOrderSpec.executeChecked step
      (NativeBuilderLifecycle.nativeWalk (prior ++ forward m :: rest)) initial = .error e := by
  rw [payload]
  exact CircuitOrderSpec.checked_first_error step prior rest m initial current e passed failed

#print axioms payload
#print axioms coefficients_preserved
#print axioms reject
#print axioms first_rejection
#print axioms planned_snapshot
#print axioms snapshot
#print axioms first_error
end BuilderMethods
