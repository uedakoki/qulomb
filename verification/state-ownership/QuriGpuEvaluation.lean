namespace QuriGpuEvaluation

open GpuReturnReentry
open CircuitOrderSpec (executeChecked)

-- Each actual device block must refine its constituent gates. This local
-- premise is taken from the separate raw GPU scheduling proof boundary.
def runBlocks (run : S → List G → Except E S) (s : S) (blocks : List (List G)) :
    Except E S :=
  blocks.foldlM run s

theorem run_refines (act : S → G → Except E S) (run : S → List G → Except E S)
    (blocks : List (List G)) (s : S)
    (localStep : ∀ s gates, run s gates = executeChecked act gates s) :
    runBlocks run s blocks = executeChecked act blocks.flatten s := by
  induction blocks generalizing s with
  | nil => rfl
  | cons first rest ih =>
    change (run s first).bind (fun next => runBlocks run next rest) = _
    rw [List.flatten_cons, CircuitOrderSpec.checked_append, localStep]
    simp only [ih]

-- The independently represented native occurrences omit no-effect identities
-- before this join. The checked append must emit each such occurrence once.
def sourceOccurrences (ordered : List G) : List G :=
  if sourceAppendTwice then ordered.flatMap (fun gate => [gate, gate]) else ordered

def sourceGates (original : List G) : List G :=
  sourceOccurrences (if sourceReverse then original.reverse else original)

-- The observation receives the same retained result reached by this call.
def raw (admit : S → Except E Unit) (plan : Backend → List G → Except E (List (List G)))
    (run : Backend → S → List G → Except E S)
    (observe : Backend → S → Except E (A × A)) (join : A × A → V)
    (device : Backend) (initial : S) (original : List G) : Except E V := do
  admit initial
  let blocks ← plan device (sourceGates original)
  let reached ← runBlocks (run device) initial blocks
  let (re, im) ← observe device reached
  return join (if sourceImagFirst device then (im, re) else (re, im))

def wrap (reentry : V → Except F W) (translate : E → F)
    (result : Except E V) : Except F (W × List G) := do
  let native ← result.mapError translate
  let usable ← reentry native
  return (usable, [])

-- Publication uses the existing bounded policy, not an extra normalization.
def reentry (ok : Reusable.State n → Bool)
    (repair : Reusable.State n → Option (Reusable.State n))
    (widen : Reusable.State n → W) (refusal : F) (upper : Reusable.Upper)
    (v : Reusable.State n) : Except F W :=
  match Reusable.checked ok repair upper Reusable.sourceLimit32 v with
  | none => .error refusal
  | some allowed => .ok (widen allowed)

theorem public_route (admit : S → Except E Unit)
    (plan : Backend → List G → Except E (List (List G)))
    (run : Backend → S → List G → Except E S)
    (observe : Backend → S → Except E (A × A)) (join : A × A → V)
    (device : Backend) (initial : S) (original : List G) (blocks : List (List G))
    (act : S → G → Except E S) (reuse : V → Except F W) (translate : E → F)
    (admitted : admit initial = .ok ())
    (selected : plan device original = .ok blocks) (covers : blocks.flatten = original)
    (localStep : ∀ s gates, run device s gates = executeChecked act gates s) :
    wrap (G := G) reuse translate (raw admit plan run observe join device initial original) =
      wrap reuse translate ((executeChecked act original initial).bind
        (fun reached => (observe device reached).map join)) := by
  have order : (if sourceReverse then original.reverse else original) = original := rfl
  have once : sourceOccurrences original = original := rfl
  have same : sourceGates original = original := by simpa only [sourceGates, order] using once
  have ordered : sourceImagFirst device = false := by cases device <;> rfl
  simp only [raw, same, admitted, selected, ordered, Bind.bind, Except.bind, Pure.pure,
    run_refines _ _ _ _ localStep, covers]
  cases executeChecked act original initial with
  | error e => rfl
  | ok result => cases observe device result <;> rfl

-- Failure before any block is reached still returns the error from the staged
-- operation that was reached, without creating a result or selecting CPU.
theorem early_refusal (admit : S → Except E Unit)
    (plan : Backend → List G → Except E (List (List G)))
    (run : Backend → S → List G → Except E S)
    (observe : Backend → S → Except E (A × A)) (join : A × A → V)
    (device : Backend) (initial : S) (original : List G) (first : E)
    (reuse : V → Except F W) (translate : E → F)
    (rejected : admit initial = .error first ∨
      (admit initial = .ok () ∧ plan device original = .error first)) :
    wrap (G := G) reuse translate (raw admit plan run observe join device initial original) =
      .error (translate first) := by
  have order : (if sourceReverse then original.reverse else original) = original := rfl
  have once : sourceOccurrences original = original := rfl
  have same : sourceGates original = original := by simpa only [sourceGates, order] using once
  rcases rejected with bad | ⟨ok, bad⟩
  · simp [wrap, raw, bad, Bind.bind, Except.bind, Except.mapError]
  · simp [wrap, raw, same, ok, bad, Bind.bind, Except.bind, Except.mapError]

-- Require both early errors before the ordinary post-admission check.
example (admit : S → Except E Unit)
    (plan : Backend → List G → Except E (List (List G)))
    (run : Backend → S → List G → Except E S)
    (observe : Backend → S → Except E (A × A)) (join : A × A → V)
    (device : Backend) (initial : S) (original : List G) (first : E)
    (reuse : V → Except F W) (translate : E → F)
    (rejected : admit initial = .error first ∨
      (admit initial = .ok () ∧ plan device original = .error first)) :
    wrap (G := G) reuse translate (raw admit plan run observe join device initial original) =
      .error (translate first) :=
  early_refusal admit plan run observe join device initial original first reuse translate rejected

-- Require the ordinary type over an arbitrary original ordered gate list.
example (admit : S → Except E Unit)
    (plan : Backend → List G → Except E (List (List G)))
    (run : Backend → S → List G → Except E S)
    (observe : Backend → S → Except E (List A × List A))
    (encode : List (A × A) → Reusable.State n)
    (device : Backend) (initial : S) (original : List G) (blocks : List (List G))
    (act : S → G → Except E S) (translate : E → F)
    (ok : Reusable.State n → Bool) (repair : Reusable.State n → Option (Reusable.State n))
    (widen : Reusable.State n → W) (refusal : F) (upper : Reusable.Upper)
    (admitted : admit initial = .ok ())
    (selected : plan device original = .ok blocks) (covers : blocks.flatten = original)
    (localStep : ∀ s gates, run device s gates = executeChecked act gates s) :
    let join := fun both : List A × List A =>
      encode (HostStateNumbers.sourceAmp both.1 both.2)
    let reuse := reentry ok repair widen refusal upper
    wrap (G := G) reuse translate (raw admit plan run observe join device initial original) =
      (match executeChecked act original initial with
       | .error first => .error (translate first)
       | .ok reached => match observe device reached with
         | .error first => .error (translate first)
         | .ok both => (reuse (encode (both.1.zipWith Prod.mk both.2))).map fun accepted => (accepted, [])) := by
  dsimp only
  rw [public_route _ _ _ _ _ _ _ _ _ _ _ _ admitted selected covers localStep]
  cases executeChecked act original initial with
  | error e => rfl
  | ok value =>
    cases hobs : observe device value with
    | error e => simp [wrap, Bind.bind, Except.bind, Except.map, Except.mapError, hobs]
    | ok pair =>
      cases huse : reentry ok repair widen refusal upper (encode (pair.1.zipWith Prod.mk pair.2)) <;>
        simp [wrap, Bind.bind, Except.bind, Except.map, Except.mapError, Pure.pure, hobs, huse, HostStateNumbers.sourceAmp] <;> rfl


theorem reentry_bound (ok : Reusable.State n → Bool)
    (repair : Reusable.State n → Option (Reusable.State n))
    (upper : Reusable.Upper) (before after : Reusable.State n)
    (returned : Reusable.checked ok repair upper Reusable.sourceLimit32 before = some after) :
    ok after = true ∧ Reusable.checked ok repair upper Reusable.sourceLimit32 after = some after ∧
      (ok before = true → before = after) ∧
      (((Reusable.coords before after).map Reusable.exactChange).sum ≤ Rat.divInt 1 100000 * Rat.divInt 1 100000) :=
  Reusable.accepted_fixed ok repair upper Reusable.sourceLimit32 (Rat.divInt 1 100000) before after
    (by decide) (by rw [Rat.divInt_mul_divInt]; decide) returned

-- Check both public outcomes independently of reentry: accepting a repaired
-- state must return that state, and a rejected state publishes no tuple.
example (ok : Reusable.State n → Bool)
    (repair : Reusable.State n → Option (Reusable.State n))
    (widen : Reusable.State n → W) (refusal : F) (upper : Reusable.Upper)
    (before : Reusable.State n) :
    let checked := Reusable.checked ok repair upper Reusable.sourceLimit32 before
    let result := wrap (G := G) (E := E) (reentry ok repair widen refusal upper) translate (.ok before)
    (∀ allowed, checked = some allowed → result = .ok (widen allowed, [])) ∧
      (checked = none → result = .error refusal) := by
  dsimp only
  constructor
  · intro allowed accepted
    simp [wrap, reentry, accepted, Bind.bind, Except.bind, Except.mapError, Pure.pure] <;> rfl
  · intro rejected
    simp [wrap, reentry, rejected, Bind.bind, Except.bind, Except.mapError]


end QuriGpuEvaluation
