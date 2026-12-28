namespace ConcreteCircuit

/-- Specification: every admitted position contributes either its unchanged
    translated payload or no gate (validated Identity). The result is ordered. -/
theorem ordered (translate : Nat × G → Except E (Option P))
    (gates : List G) (payload : Nat × G → Option P)
    (valid : ∀ item ∈ gates.zipIdx.map Prod.swap, translate item = .ok (payload item)) :
    sourceLoop translate gates = .ok ((gates.zipIdx.map Prod.swap).filterMap payload) := by
  unfold sourceLoop
  have walk (items : List (Nat × G))
      (ok : ∀ item ∈ items, translate item = .ok (payload item)) :
      items.mapM translate = .ok (items.map payload) := by
    induction items with
    | nil => rfl
    | cons item rest ih =>
      rw [List.mapM_cons, ok item (by simp), ih (fun i hi => ok i (by simp [hi]))]
      rfl
  rw [walk _ valid]
  change Except.ok ((List.map payload _).filterMap id) = _
  simp [List.filterMap_map]

/-- The least rejected gate determines the error; final snapshot is not run. -/
theorem first_failure (translate : Nat × G → Except E (Option P))
    (snapshot : List P → Except E C) (before after : List G) (bad : G) (err : E)
    (validPrefix : ∃ done, (before.zipIdx.map Prod.swap).mapM translate = .ok done)
    (reject : translate (before.length, bad) = .error err) :
    sourceFinish translate snapshot (before ++ bad :: after) = .error err := by
  obtain ⟨done, prefix_ok⟩ := validPrefix
  unfold sourceFinish sourceLoop
  rw [List.zipIdx_append, List.map_append, List.mapM_append, prefix_ok]
  simp [List.zipIdx_cons, reject]
  rfl

end ConcreteCircuit
