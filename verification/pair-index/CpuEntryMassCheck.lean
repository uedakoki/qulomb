namespace InitialStateHandoff
open HostStateNumbers

example (rn : Rat → Rat) (p : Precision) (n : Nat)
    (input : DecodedInput) (values : List Amp) (shape : input.length = n)
    (same : input.mapM id = some values) (within : ∀ a ∈ values, tooLarge p a = false)
    (localErr residualErr finalErr : Rat)
    (terms : ScalarAngle.close ((values.map (localMass rn p)).sum)
      (InitialStateHandoff.mass values) localErr)
    (residual : ScalarAngle.close (ledger rn (0,0) (reachedJobs rn p (0,0) values)) 0 residualErr)
    (last : let out := (reachedJobs rn p (0,0) values).foldl (step rn) (0,0)
      ScalarAngle.close (rn (sourceFinish rn out - 1))
        (HostStateNumbers.mass out - 1) finalErr)
    (requested : Precision) (reserved : Bool)
    (raw : List Rat × List Rat → Except E S) :
    let m := InitialStateHandoff.mass values
    let e := localErr + residualErr + finalErr
    (1 - tolerance p + e ≤ m ∧ m ≤ 1 + tolerance p - e →
      runInput rn p requested n input reserved raw =
        (if p ≠ requested then .error (.inl .precision)
         else if !reserved then .error (.inl .resource)
         else (raw (values.map Prod.fst, values.map Prod.snd)).mapError Sum.inr)) ∧
    ((m < 1 - tolerance p - e ∨ 1 + tolerance p + e < m) →
      runInput rn p requested n input reserved raw = .error (.inl .norm)) :=
  true_input_norm_to_raw rn p n input values shape same within
    localErr residualErr finalErr terms residual last requested reserved raw

example (rn : Rat → Rat) (stored requested : Precision) (n : Nat)
    (input : DecodedInput) (reserved : Bool) (missing : input.mapM id = none) :
    prepared rn stored requested n input reserved =
      .error (if input.length ≠ n then .shape else .nonfinite) :=
  prepared_first_content_error rn stored requested n input reserved missing

-- Check the complete decision table, not only the branches covered when
-- all finite rows are small enough to accumulate.
example (rn : Rat → Rat) (stored requested : Precision)
    (n : Nat) (input : DecodedInput) (reserved : Bool) :
    prepared rn stored requested n input reserved =
      (if input.length ≠ n then .error .shape
       else match input.mapM id with
       | none => .error .nonfinite
       | some values =>
         if stored = .f64 ∧
           (∃ a ∈ values, a.1 < -2 ∨ 2 < a.1 ∨ a.2 < -2 ∨ 2 < a.2) then .error .norm
         else
           let sum := (reachedJobs rn stored (0,0) values).foldl (step rn) (0,0)
           let measured := rn (sourceFinish rn sum - 1)
           if -tolerance stored ≤ measured ∧ measured ≤ tolerance stored then
             if stored ≠ requested then .error .precision
             else if !reserved then .error .resource
             else .ok (values.map Prod.fst, values.map Prod.snd)
           else .error .norm) :=
  prepared_machine_priority rn stored requested n input reserved

example (rn : Rat → Rat) (stored requested : Precision)
    (n : Nat) (input : DecodedInput) (reserved : Bool)
    (first : Outcome) (failure : prepared rn stored requested n input reserved = .error first)
    (call : List Rat × List Rat → Except E S) :
    runInput rn stored requested n input reserved call = .error (.inl first) :=
  refused_sends_no_planes rn stored requested n input reserved call first failure

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  let endpoints := #[``true_input_norm_to_raw, ``prepared_first_content_error,
    ``prepared_machine_priority, ``refused_sends_no_planes]
  for checked in endpoints do
    let axioms ← Lean.collectAxioms checked
    let extra := axioms.filter (fun ax => !allowed.contains ax)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom at the CPU array admission boundary: {extra.toList}"
  Lean.logInfo "CPU array admission: axiom allowlist checked"

end InitialStateHandoff
