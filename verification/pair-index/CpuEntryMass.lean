namespace InitialStateHandoff

open HostStateNumbers

abbrev DecodedInput := List (Option Amp)
abbrev SumState := Rat × Rat

def tooLarge (p : Precision) (a : Amp) : Bool :=
  match p with
  | .f32 => false
  | .f64 => decide (a.1 < -2 ∨ 2 < a.1 ∨ a.2 < -2 ∨ 2 < a.2)

def localMass (rn : Rat → Rat) (p : Precision) (a : Amp) : Rat :=
  match p with
  | .f32 => rn (a.1*a.1 + a.2*a.2)
  | .f64 => sourceProbability rn a

private def absRat (x : Rat) : Rat := if x < 0 then -x else x

def localJob (rn : Rat → Rat) (p : Precision) (sum : SumState) (a : Amp) : Job :=
  let w := localMass rn p a
  (decide (absRat w ≤ absRat sum.1), w)

def pushMass (rn : Rat → Rat) (p : Precision) (state : Option SumState)
    (a : Amp) : Option SumState :=
  state.bind fun sum =>
    if tooLarge p a then none
    else
      some (step rn sum (localJob rn p sum a))

/-- An unavailable element is a non-finite real or imaginary component. The inner
    none is the f64 oversize latch; even then a later non-finite value still wins. -/
def scan (rn : Rat → Rat) (p : Precision) :
    Option SumState → DecodedInput → Option (Option SumState)
  | sum, [] => some sum
  | _, none :: _ => none
  | sum, some a :: tail => scan rn p (pushMass rn p sum a) tail

theorem scan_decodes_whole_input (rn : Rat → Rat) (p : Precision)
    (input : DecodedInput) (sum : Option SumState) :
    scan rn p sum input = (input.mapM id).map (List.foldl (pushMass rn p) sum) := by
  induction input generalizing sum with
  | nil => rfl
  | cons head tail ih =>
    cases head with
    | none => rfl
    | some a =>
      rw [scan, ih]
      cases opt : tail.mapM id <;> simp [List.mapM_cons, opt]

/-- Exact values of the rounded source's binary64 threshold words. No new
    public accuracy convention is inferred from the choice of these words. -/
def tolerance : Precision → Rat
  | .f32 => 5902958103587057 / 590295810358705651712
  | .f64 => 4951760157141521 / 4951760157141521099596496896

theorem source_uses_same_threshold (p : Precision) : sourceTolerance p = tolerance p := by
  cases p <;> rfl

def compareNorm (rn : Rat → Rat) (p : Precision) (sum : SumState) : Bool :=
  let diff := rn (sourceFinish rn sum - 1)
  decide (-sourceTolerance p ≤ diff ∧ diff ≤ sourceTolerance p)

def validateInput (rn : Rat → Rat) (p : Precision) (n : Nat)
    (input : DecodedInput) : Outcome :=
  if input.length ≠ n then .shape
  else
    match scan rn p (some (0, 0)) input with
    | none => .nonfinite
    | some none => .norm
    | some (some sum) => if compareNorm rn p sum then .accepted else .norm

theorem nonfinite_beats_norm (rn : Rat → Rat) (p : Precision)
    (input : DecodedInput) (n : Nat) (width : input.length = n)
    (missing : input.mapM id = none) :
    validateInput rn p n input = .nonfinite := by
  simp [validateInput, width, scan_decodes_whole_input, missing]

theorem mass_comparison_has_margin {compared exact error tol : Rat}
    (ledger : ScalarAngle.close compared (exact-1) error) :
    (((1 - tol + error ≤ exact) ∧ (exact ≤ 1 + tol - error)) →
      (-tol ≤ compared ∧ compared ≤ tol)) ∧
    ((exact < 1 - tol - error ∨ 1 + tol + error < exact) →
      ¬(-tol ≤ compared ∧ compared ≤ tol)) := by
  simp only [ScalarAngle.close] at ledger
  grind

def reachedJobs (rn : Rat → Rat) (p : Precision) : SumState → List Amp → List Job
  | _, [] => []
  | sum, a :: tail =>
    let j := localJob rn p sum a
    j :: reachedJobs rn p (step rn sum j) tail

theorem local_jobs_from_same_planes (rn : Rat → Rat) (p : Precision)
    (sum : SumState) (values : List Amp) (within : ∀ a ∈ values, tooLarge p a = false) :
    values.foldl (pushMass rn p) (some sum) =
        some ((reachedJobs rn p sum values).foldl (step rn) sum) ∧
    (reachedJobs rn p sum values).map Prod.snd = values.map (localMass rn p) := by
  induction values generalizing sum with
  | nil => simp [reachedJobs]
  | cons a tail ih =>
    have current := within a (by simp)
    have rest : ∀ b ∈ tail, tooLarge p b = false := fun b hb => within b (by simp [hb])
    obtain ⟨advance, weights⟩ := ih (step rn sum (localJob rn p sum a)) rest
    constructor
    · simpa [reachedJobs, pushMass, current] using advance
    · simp [reachedJobs, weights, show (localJob rn p sum a).2 = localMass rn p a from rfl]

private theorem combined_mass_error (d computed exact localTerms residual a b c : Rat)
    (computedEq : computed = localTerms + residual)
    (terms : ScalarAngle.close localTerms exact a)
    (remainder : ScalarAngle.close residual 0 b)
    (last : ScalarAngle.close d (computed-1) c) :
    ScalarAngle.close d (exact-1) (a+b+c) := by
  simp only [ScalarAngle.close] at *
  grind

/-- Assembly of the actual signed residual and component contributions, not an
    assumed accepted norm. The final rounding error covers both the finish and
    subtraction used to form the signed observation. -/
theorem observed_mass_of_same_rows (rn : Rat → Rat) (precision : Precision)
    (values : List Amp) (within : ∀ a ∈ values, tooLarge precision a = false)
    (localErr residualErr finalErr : Rat)
    (terms : ScalarAngle.close ((values.map (localMass rn precision)).sum)
      (InitialStateHandoff.mass values) localErr)
    (remainder : ScalarAngle.close
      (ledger rn (0,0) (reachedJobs rn precision (0,0) values)) 0 residualErr)
    (last : let out := (reachedJobs rn precision (0,0) values).foldl (step rn) (0,0)
      ScalarAngle.close (rn (sourceFinish rn out - 1))
        (HostStateNumbers.mass out - 1) finalErr) :
    ∃ out, values.foldl (pushMass rn precision) (some (0,0)) = some out ∧
      ScalarAngle.close (rn (sourceFinish rn out - 1))
        (InitialStateHandoff.mass values - 1) (localErr + residualErr + finalErr) := by
  let jobs := reachedJobs rn precision (0,0) values
  let out := jobs.foldl (step rn) (0,0)
  obtain ⟨ran, weights⟩ := local_jobs_from_same_planes rn precision (0,0) values within
  change jobs.map Prod.snd = values.map (localMass rn precision) at weights
  have zero : HostStateNumbers.mass ((0 : Rat), (0 : Rat)) = 0 := by exact Rat.zero_add 0
  have ledger_result : HostStateNumbers.mass out =
      (values.map (localMass rn precision)).sum + ledger rn (0,0) jobs := by
    simpa only [zero, Rat.zero_add, weights] using HostStateNumbers.norm_trace rn jobs (0,0)
  exact ⟨out, ran, combined_mass_error _ _ _ _ _ _ _ _
    ledger_result terms remainder last⟩

theorem validation_of_same_mass (rn : Rat → Rat) (p : Precision) (dims : Nat)
    (input : DecodedInput) (values : List Amp)
    (shape : input.length = dims) (decoded : input.mapM id = some values)
    (within : ∀ a ∈ values, tooLarge p a = false)
    (localErr residualErr finalErr : Rat)
    (localTerms : ScalarAngle.close ((values.map (localMass rn p)).sum)
      (InitialStateHandoff.mass values) localErr)
    (residual : ScalarAngle.close (ledger rn (0,0) (reachedJobs rn p (0,0) values)) 0 residualErr)
    (last : let out := (reachedJobs rn p (0,0) values).foldl (step rn) (0,0)
      ScalarAngle.close (rn (sourceFinish rn out - 1))
        (HostStateNumbers.mass out - 1) finalErr) :
    let m := InitialStateHandoff.mass values
    let e := localErr + residualErr + finalErr
    (1 - tolerance p + e ≤ m ∧ m ≤ 1 + tolerance p - e →
      validateInput rn p dims input = .accepted) ∧
    ((m < 1 - tolerance p - e ∨ 1 + tolerance p + e < m) →
      validateInput rn p dims input = .norm) := by
  obtain ⟨out, folded, actual⟩ :=
    observed_mass_of_same_rows rn p values within localErr residualErr finalErr
      localTerms residual last
  obtain ⟨inside, outside⟩ := mass_comparison_has_margin (tol := tolerance p) actual
  constructor
  · intro margin
    have pass := inside margin
    simp [validateInput, shape, scan_decodes_whole_input, decoded, folded, compareNorm, source_uses_same_threshold, pass]
  · intro margin
    have reject := outside margin
    simp [validateInput, shape, scan_decodes_whole_input, decoded, folded, compareNorm, source_uses_same_threshold, reject]


def split (input : List Amp) : List Rat × List Rat :=
  (input.map Prod.fst, input.map Prod.snd)

/-- The caller receives the exact observations checked by the decision, in the
    same order and split into real and imaginary planes, or is not called. -/
def prepared (rn : Rat → Rat) (stored requested : Precision) (n : Nat)
    (input : DecodedInput) (reserved : Bool) : Except Outcome (List Rat × List Rat) := do
  match validateInput rn stored n input with
  | .accepted =>
    if stored ≠ requested then .error .precision
    else if !reserved then .error .resource
    else
      match input.mapM id with
      | none => .error .nonfinite
      | some accepted => .ok (split accepted)
  | failure => .error failure

theorem prepared_same_accepted_planes (rn : Rat → Rat) (p : Precision)
    (n : Nat) (input : DecodedInput) (values : List Amp)
    (width : input.length = n) (same : input.mapM id = some values)
    (ready : ∃ state, values.foldl (pushMass rn p) (some (0,0)) = some state ∧
      compareNorm rn p state) :
    prepared rn p p n input true = .ok (values.map Prod.fst, values.map Prod.snd) := by
  obtain ⟨state, accumulated, compared⟩ := ready
  simp [prepared, validateInput, width, scan_decodes_whole_input, same, accumulated,
    compared, split]

theorem prepared_first_content_error (rn : Rat → Rat) (stored requested : Precision)
    (n : Nat) (input : DecodedInput) (reserved : Bool)
    (missing : input.mapM id = none) :
    prepared rn stored requested n input reserved =
      .error (if input.length ≠ n then .shape else .nonfinite) := by
  by_cases width : input.length = n
  · simp [prepared, nonfinite_beats_norm rn stored input n width missing, width]
  · simp [prepared, validateInput, width]

private theorem latch_stays_set (rn : Rat → Rat) (p : Precision) (values : List Amp) :
    values.foldl (pushMass rn p) none = none := by
  induction values with
  | nil => rfl
  | cons a tail ih => simpa [pushMass] using ih

private theorem latch_iff (rn : Rat → Rat) (p : Precision) (values : List Amp)
    (sum : SumState) :
    values.foldl (pushMass rn p) (some sum) = none ↔
      ∃ a ∈ values, tooLarge p a = true := by
  induction values generalizing sum with
  | nil => simp
  | cons a tail ih =>
    cases large : tooLarge p a with
    | false =>
      simpa [pushMass, large, List.mem_cons] using ih (step rn sum (localJob rn p sum a))
    | true =>
      simp [pushMass, large, latch_stays_set, List.mem_cons]

/-- Complete machine-level order, including the priority of a late nonfinite
    component over an already-latched f64 oversize and both computed
    comparison outcomes. The exact-mass margin is a separate theorem. -/
theorem prepared_machine_priority (rn : Rat → Rat) (stored requested : Precision)
    (n : Nat) (input : DecodedInput) (reserved : Bool) :
    prepared rn stored requested n input reserved =
      (if input.length ≠ n then .error .shape
       else match input.mapM id with
       | none => .error .nonfinite
       | some values =>
         if stored = .f64 ∧
           ∃ a ∈ values, a.1 < -2 ∨ 2 < a.1 ∨ a.2 < -2 ∨ 2 < a.2 then .error .norm
         else
           let sum := (reachedJobs rn stored (0,0) values).foldl (step rn) (0,0)
           let observed := rn (sourceFinish rn sum - 1)
           if -tolerance stored ≤ observed ∧ observed ≤ tolerance stored then
             if stored ≠ requested then .error .precision
             else if !reserved then .error .resource
             else .ok (values.map Prod.fst, values.map Prod.snd)
           else .error .norm) := by
  by_cases shape : input.length = n
  · cases decoded : input.mapM id with
    | none => simp [prepared, nonfinite_beats_norm rn stored input n shape decoded, shape]
    | some values =>
      have branch : (∃ a ∈ values, tooLarge stored a = true) ↔
          (stored = .f64 ∧ ∃ a ∈ values, a.1 < -2 ∨ 2 < a.1 ∨ a.2 < -2 ∨ 2 < a.2) := by
        cases stored <;> simp [tooLarge]
      by_cases large : ∃ a ∈ values, tooLarge stored a = true
      · have stopped := (latch_iff rn stored values (0,0)).mpr large
        have error : validateInput rn stored n input = .norm := by
          simp [validateInput, shape, scan_decodes_whole_input, decoded, stopped]
        obtain ⟨precision, bound⟩ := branch.mp large
        subst stored
        simp [prepared, error, shape, bound]
      · have within : ∀ a ∈ values, tooLarge stored a = false := by
          intro a member
          cases atA : tooLarge stored a with
          | false => rfl
          | true => exact (large ⟨a, member, atA⟩).elim
        have reached := (local_jobs_from_same_planes rn stored (0,0) values within).1
        have ordinary := mt branch.mpr large
        have correctShape : ¬ input.length ≠ n := fun bad => bad shape
        let sum := (reachedJobs rn stored (0,0) values).foldl (step rn) (0,0)
        let tested := rn (sourceFinish rn sum - 1)
        have compared : compareNorm rn stored sum =
            decide (-tolerance stored ≤ tested ∧ tested ≤ tolerance stored) := by
          simp only [compareNorm, source_uses_same_threshold, tested]
        change values.foldl (pushMass rn stored) (some (0,0)) = some sum at reached
        simp only [prepared, validateInput, ite_eq_right correctShape,
          scan_decodes_whole_input, decoded, Option.map_some, reached, ite_eq_right ordinary,
          compared, decide_eq_true_eq, split]
        by_cases pass : -tolerance stored ≤ tested ∧ tested ≤ tolerance stored
        all_goals
          dsimp [tested, sum] at pass ⊢
          simp [pass]
  · simp [prepared, validateInput, shape]

/-- Reuse the checked initial planes as the input synthesized for the chosen raw
    caller. No layout, allocation or gate-leaf correctness is assumed here. -/
def runInput (rn : Rat → Rat) (stored requested : Precision) (n : Nat)
    (input : DecodedInput) (reserved : Bool)
    (raw : List Rat × List Rat → Except E S) : Except (Outcome ⊕ E) S :=
  match prepared rn stored requested n input reserved with
  | .error error => .error (.inl error)
  | .ok planes => (raw planes).mapError Sum.inr

theorem refused_sends_no_planes (rn : Rat → Rat) (stored requested : Precision)
    (n : Nat) (input : DecodedInput) (reserved : Bool)
    (raw : List Rat × List Rat → Except E S) (first : Outcome)
    (refused : prepared rn stored requested n input reserved = .error first) :
    runInput rn stored requested n input reserved raw = .error (.inl first) := by
  simp [runInput, refused]

theorem true_input_norm_to_raw (rn : Rat → Rat) (p : Precision) (n : Nat)
    (input : DecodedInput) (values : List Amp) (shape : input.length = n)
    (same : input.mapM id = some values) (within : ∀ a ∈ values, tooLarge p a = false)
    (localErr residualErr finalErr : Rat)
    (localTerms : ScalarAngle.close ((values.map (localMass rn p)).sum)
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
      runInput rn p requested n input reserved raw = .error (.inl .norm)) := by
  obtain ⟨accept, refuse⟩ :=
    validation_of_same_mass rn p n input values shape same within
      localErr residualErr finalErr localTerms residual last
  constructor
  · intro margin
    by_cases precision : p = requested
    · subst requested
      cases reserved <;> simp [runInput, prepared, accept margin, same, split]
    · simp [runInput, prepared, accept margin, precision]
  · intro margin
    simp [runInput, prepared, refuse margin]

end InitialStateHandoff
