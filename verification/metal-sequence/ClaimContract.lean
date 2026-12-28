import CausalClaim

open MetalSchedule MetalCausal

-- Keep the public proof statements in use; checking only their names or
-- foundations does not reject a weakened success or rejection theorem.
variable {H V E : Type} [DecidableEq H]

-- A returned role table must not give either scratch input or the
-- immutable coefficients/masks any write permission.
example (shape : Stage) :
    roles true shape =
      match shape with
      | .fused => [1, 1, 2, 2]
      | .unitary => [1, 1, 2, 2, 1, 1, 1, 1]
      | .inPlace => [3, 3] :=
  copied_roles shape

example (s : State H V E) (jobs : List (Job V E)) (optimal : s.banks.distinct) :
    let b := (jobs.foldl (projectStep true) s).banks
    (b,b) = (jobs.map Job.shape).foldl advance (s.banks,s.banks) ∧ b.distinct :=
  prefix_ownership s jobs optimal

example (s : State H V E) (jobs : List (Job V E)) (initial : V) (ideal : Job V E → V → V)
    (start : live s = .ok initial)
    (steps : ∀ job ∈ jobs, ∀ input, job.body input = .ok (ideal job input)) :
    finish (.ok ()) (live (jobs.foldl (projectStep true) s)) =
      (.ok (jobs.foldl (fun value job => ideal job value) initial), 2) :=
  clean_prefix s jobs initial ideal start steps

example (s : State H V E) (before after : List (Job V E)) (job : Job V E)
    (initial reached : V) (root : E) (fence : Except E Unit)
    (start : live s = .ok initial)
    (beforeOk : tryStages initial (before.map Job.body) = .ok reached)
    (fails : job.body reached = .error root) :
    finish fence (live ((before ++ job :: after).foldl (projectStep true) s)) =
      (.error (.backendExecutionFailed root), 0) :=
  causal_no_publish s before after job initial reached root fence start beforeOk fails

example (s : State H V E) (job : Job V E) (input result : V) (root : E)
    (usesScratch : job.shape ≠ .inPlace) (start : live s = .ok input)
    (stale : s.pair (outgoing s job) = .error root) (ok : job.body input = .ok result) :
    finish (.ok ()) (live (projectStep true s job)) = (.ok result, 2) ∧
    finish (.ok ()) (live (projectStep false s job)) = (.error (.backendExecutionFailed root), 0) :=
  compiled_repairs s job input result root usesScratch start stale ok
