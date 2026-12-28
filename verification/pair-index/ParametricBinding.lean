namespace ParametricBinding

/-- Registration is positional; parameter identity is not its display name. -/
theorem registered_value_at (slots : List Nat) (values : List Rat)
    (sameLength : slots.length = values.length) (i : Nat) (hi : i < slots.length) :
    (sourcePairs slots values)[i]? = some (slots[i], values[i]'(sameLength ▸ hi)) := by
  rw [sourcePairs, List.getElem?_zip_eq_some]
  exact ⟨List.getElem?_eq_getElem hi, List.getElem?_eq_getElem (sameLength ▸ hi)⟩

/-- Exact values use an explicit constant term. QURI's mapper instead
    represents the same constant by a named parameter set to one. -/
def term (values : Nat → Rat) : Option Nat × Rat → Rat
  | (none, coefficient) => coefficient
  | (some slot, coefficient) => coefficient * values slot

theorem affine_value (values : Nat → Rat) (terms : List (Option Nat × Rat)) :
    sourceAffine values terms = (terms.map (term values)).sum := by
  apply congrArg List.sum
  apply List.map_congr_left
  intro pair _
  rcases pair with ⟨_ | _, _⟩ <;> simp [term, sourceTerm, sourceConstant]

structure GatePayload where
  tag : String
  targets : List Nat
  paulis : List Nat
  angle : Rat
  deriving DecidableEq

inductive GateInput where
  | concrete : GatePayload → GateInput
  | parametric : String → List Nat → List Nat → List (Option Nat × Rat) → GateInput

/-- QURI's primitive Rust materialization is the typed ordered handoff.
    The exact numeric theorem concerns the rational model of its inputs. -/
def instantiate (values : Nat → Rat) : GateInput → GatePayload
  | .concrete p => p
  | .parametric name targets paulis expression =>
      ⟨name, targets, paulis, sourceAffine values expression⟩

theorem ordered_action (values : Nat → Rat) (program : List GateInput)
    (n : Nat) (hn : n < program.length) :
    (program.map (instantiate values))[n]'(by simpa using hn) =
      match program[n] with
      | .concrete p => p
      | .parametric name targets paulis expression =>
          ⟨name, targets, paulis, (expression.map (term values)).sum⟩ := by
  simp only [List.getElem_map]
  cases program[n] with
  | concrete _ => rfl
  | parametric _ _ _ _ => simp [instantiate, affine_value]

/-- The authenticated native leaf walks gates in order, consuming one
    positional value for each unbound primitive and none for concrete gates.
    A missing or surplus value never produces an immutable circuit. -/
theorem native_exact_arity (hole : G → Bool) (keep : G → P) (fill : G → Rat → P)
    (gates : List G) (values : List Rat) :
    (sourceNative hole keep fill gates values).isSome ↔
      values.length = (gates.filter hole).length := by
  induction gates generalizing values with
  | nil => cases values <;> simp [sourceNative]
  | cons gate rest ih =>
    cases h : hole gate <;> cases values <;>
      simp [sourceNative, h, ih]

/-- An affine binder supplies values by parameter identity in native gate
    order; the same parameter can contribute to any number of gates. -/
theorem native_materializes_order (angle : G → Option Rat) (keep : G → P)
    (fill : G → Rat → P) (gates : List G) :
    sourceNative (fun g => (angle g).isSome) keep fill gates (gates.filterMap angle) =
      some (gates.map fun g => (angle g).elim (keep g) (fill g)) := by
  induction gates with
  | nil => rfl
  | cons gate rest ih =>
    cases h : angle gate <;> simp [sourceNative, h, ih]

/-- The compiled plan consumes one mapped value per rotation and skips
    static gates. The bound payloads agree with direct affine evaluation. -/
def mappedAngle (point : Nat → Rat) : GateInput → Option Rat
  | .concrete _ => none
  | .parametric _ _ _ expression => some (sourceAffine point expression)

def materialize (g : GateInput) (angle : Rat) : GatePayload :=
  match g with
  | .concrete p => p
  | .parametric name targets paulis _ => ⟨name, targets, paulis, angle⟩

def bindPlan (program : List GateInput) (point : Nat → Rat) : Option (List GatePayload) :=
  sourceNative (fun g => (mappedAngle point g).isSome) (fun g => materialize g 0)
    materialize program
    (program.filterMap (mappedAngle point))

theorem compiled_matches_direct (program : List GateInput) (point : Nat → Rat) :
    bindPlan program point = some (program.map (instantiate point)) := by
  unfold bindPlan
  rw [native_materializes_order]
  apply congrArg some
  apply List.map_congr_left
  intro g _
  cases g <;> rfl

/-- Compiling a static gate leaves the slot cursor unchanged. Each rotation
    reads its own slot from the complete mapped vector, also after a prefix. -/
def readSlots (values : List Rat) : Nat → List GateInput → Option (List GatePayload)
  | _, [] => some []
  | slot, .concrete g :: rest =>
    (readSlots values slot rest).map (g :: ·)
  | slot, .parametric name targets paulis _ :: rest => do
    let angle ← values[slot]?
    let tail ← readSlots values (slot + 1) rest
    return ⟨name, targets, paulis, angle⟩ :: tail

theorem slots_in_order (point : Nat → Rat) (program : List GateInput) (prior : List Rat) :
    readSlots (prior ++ program.filterMap (mappedAngle point)) prior.length program =
      some (program.map (instantiate point)) := by
  induction program generalizing prior with
  | nil => rfl
  | cons g rest ih =>
    cases g with
    | concrete g => simp [List.filterMap_cons, readSlots, mappedAngle, ih, instantiate]
    | parametric name targets paulis expr =>
      have next := ih (prior ++ [sourceAffine point expr])
      simp only [List.append_assoc, List.singleton_append, List.length_append,
        List.length_singleton] at next
      simp [readSlots, mappedAngle, next, instantiate]

theorem slots_match_binding (program : List GateInput) (point : Nat → Rat) :
    readSlots (program.filterMap (mappedAngle point)) 0 program = bindPlan program point := by
  rw [compiled_matches_direct]
  exact slots_in_order point program []

/-- Each accepted point starts with the same template. A rejected point
    publishes no circuit and does not consume any slots of the next call. -/
theorem reuse_after_rejection (program : List GateInput) (before after : Nat → Rat)
    (failure : E) :
    ([.ok before, .error failure, .ok after] : List (Except E (Nat → Rat))).map
      (fun result => result.map (bindPlan program)) =
      [.ok (some (program.map (instantiate before))), .error failure,
       .ok (some (program.map (instantiate after)))] := by
  simp [Except.map, compiled_matches_direct]

/-- The first failure in value order is returned even when later values fail. -/
theorem first_invalid (convert : A → Except E B) (before after : List A) (bad : A) (err : E)
    (validPrefix : ∃ done, before.mapM convert = .ok done)
    (reject : convert bad = .error err) :
    (before ++ bad :: after).mapM convert = .error err := by
  obtain ⟨done, prefix_ok⟩ := validPrefix
  rw [List.mapM_append, List.mapM_cons, prefix_ok, reject]
  rfl

theorem wrong_length_first (convert : A → Except E B) (values : List A)
    (len : Nat) (failure : E) (bad : values.length ≠ len) :
    sourceValues convert values len failure = .error failure := by
  simp [sourceValues, bad]

/-- The four public stages distinguish binder inputs from its concrete
    output and from native execution. The first error is never published
    as a partially converted circuit. -/
theorem rejected_binding (stages : Except E Unit) (count : Except E Nat)
    (values : Nat → Except E V) (bind : V → Except E C)
    (concrete : C → Except E R) (n : Nat) (v : V) (err : E)
    (g : stages = .ok ()) (c : count = .ok n) (x : values n = .ok v)
    (bad : bind v = .error err) :
    sourceBoundary stages count values bind concrete = .error err := by
  unfold sourceBoundary
  rw [g, c]
  change (values n >>= fun value => bind value >>= concrete) = _
  rw [x]
  change (bind v >>= concrete) = _
  rw [bad]
  rfl

theorem successful_binding (stages : Except E Unit) (count : Except E Nat)
    (values : Nat → Except E V) (bind : V → Except E C)
    (concrete : C → Except E R) (n : Nat) (v : V) (bound : C)
    (g : stages = .ok ()) (c : count = .ok n) (x : values n = .ok v)
    (b : bind v = .ok bound) :
    sourceBoundary stages count values bind concrete = concrete bound := by
  unfold sourceBoundary
  rw [g, c]
  change (values n >>= fun value => bind value >>= concrete) = _
  rw [x]
  change (bind v >>= concrete) = _
  rw [b]
  rfl

/-- Keep the CPython summation envelope as a separate premise. A term
    is (rounded product, exact product, allowed product error). This works
    for any number of terms and does not pretend that built-in sum is a
    naive left fold on each supported CPython version. -/
theorem affine_error (terms : List (Rat × Rat × Rat)) (actual summationError : Rat)
    (products : ∀ t ∈ terms, ScalarAngle.close t.1 t.2.1 t.2.2)
    (summation : ScalarAngle.close actual (terms.map Prod.fst).sum summationError) :
    ScalarAngle.close actual (terms.map (fun t => t.2.1)).sum
      ((terms.map (fun t => t.2.2)).sum + summationError) := by
  have term_bound (ts : List (Rat × Rat × Rat))
      (ok : ∀ t ∈ ts, ScalarAngle.close t.1 t.2.1 t.2.2) :
      ScalarAngle.close (ts.map Prod.fst).sum (ts.map (fun t => t.2.1)).sum
        (ts.map (fun t => t.2.2)).sum := by
    induction ts with
    | nil => simp [ScalarAngle.close] <;> grind
    | cons t rest ih =>
      have first := ok t (by simp)
      have latter := ih (fun p hp => ok p (by simp [hp]))
      simp only [List.map_cons, List.sum_cons]
      grind [ScalarAngle.close]
  have bound := term_bound terms products
  grind [ScalarAngle.close]

#print axioms slots_match_binding
#print axioms compiled_matches_direct
#print axioms reuse_after_rejection
#print axioms registered_value_at
#print axioms native_materializes_order
#print axioms affine_error

end ParametricBinding
