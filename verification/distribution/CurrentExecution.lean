abbrev Native := NativeCall.Method

def forward : Native → Native
  | .named q k => .named q (NativeCall.fromMethod k)
  | m => m

def nativeAppend (p : AppendEffects Native E) (live : List Native)
    (step : Except Fault (Option Native)) : Except (Fault ⊕ E) (List Native) := do
  let some m ← step.mapError Sum.inl | return live
  let result := push p (forward m) live
  let _ ← result.1.mapError Sum.inr
  return result.2

theorem native_append (p : AppendEffects Native E) :
    nativeAppend p = appendOne p Prod.fst := by
  funext live step
  cases step with
  | error => rfl
  | ok v =>
    cases v with
    | none => rfl
    | some m =>
      have same : forward m = m := by
        cases m with
        | named q k => cases k <;> rfl
        | _ => rfl
      simp only [nativeAppend, appendOne, Except.mapError, Bind.bind, Except.bind, same,
        append_commits_once_or_preserves_prefix, expectedPush]
      cases admit p m live <;> rfl

def publicBuild (math : Math) (n : Nat) (gates : List Gate) (p : AppendEffects Native E)
    (prepare : List Native → Except E Unit) (copy : Native → Except E Native) :=
  ((gates.map (stateStep ∘ dispatch math false n)).foldlM (nativeAppend p) []).bind
    fun live => (build prepare copy live).mapError Sum.inr

theorem public_snapshot (math : Math) (n : Nat) (gates : List Gate) (p : AppendEffects Native E)
    (prepare : List Native → Except E Unit) (copy : Native → Except E Native) :
    publicBuild math n gates p prepare copy =
      (scan p Prod.fst [] (gates.map (stateStep ∘ dispatch math false n))).bind
        fun live => (build prepare copy live).mapError Sum.inr := by
  rw [publicBuild, native_append, sequential]
  cases scan p Prod.fst [] (gates.map (stateStep ∘ dispatch math false n)) with
  | error => rfl
  | ok ms => simp [Except.map, Except.bind]

private theorem blocks_checked {S : Type} (step : S → Native → Except E S)
    (blocks : List (PlanModel.Block Native)) (initial : S) :
    blocks.foldlM (fun state b => CircuitOrderSpec.executeChecked step b.payload state) initial =
      CircuitOrderSpec.executeChecked step (blocks.flatMap PlanModel.Block.payload) initial := by
  induction blocks generalizing initial with
  | nil => rfl
  | cons b bs ih =>
    rw [List.foldlM_cons, List.flatMap_cons, CircuitOrderSpec.checked_append]
    cases CircuitOrderSpec.executeChecked step b.payload initial with
    | error => rfl
    | ok s => exact ih s

theorem public_execution {S : Type} (math : Math) (n : Nat) (gates : List Gate)
    (p : AppendEffects Native E) (prepare : List Native → Except E Unit)
    (copy : Native → Except E Native) (ms : List Native)
    (ok : scan p Prod.fst [] (gates.map (stateStep ∘ dispatch math false n)) = .ok ms)
    (ready : prepare ms = .ok ()) (owned : ∀ m ∈ ms, copy m = .ok m)
    (policy : Native → PlanModel.Family) (step : S → Native → Except E S) (initial : S) :
    (publicBuild math n gates p prepare copy).map (fun live =>
      (CircuitOrderSpec.executeChecked step (NativeBuilderLifecycle.nativeWalk live) initial,
       (Refinement.collect policy live).foldlM
         (fun state b => CircuitOrderSpec.executeChecked step b.payload state) initial)) =
      .ok (CircuitOrderSpec.executeChecked step ms initial,
           CircuitOrderSpec.executeChecked step ms initial) := by
  rw [public_snapshot, ok]
  simp [Except.bind, Except.mapError, Except.map,
    built_keeps_owned_program prepare copy ms ready owned, NativeBuilderLifecycle.nativeWalk,
    blocks_checked, Refinement.collected, PlanModel.source_order]

#print axioms native_append
#print axioms public_snapshot
#print axioms public_execution
