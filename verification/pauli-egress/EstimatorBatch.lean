namespace EstimatorBatch
open PreparedOwnership PreparedCallTrace RetainedCpuPauli EstimatorHelpers
open WeightedReduction (C)

/-- Converted, nonempty rows. The route preserves the original ordered
    words (identity removed inside a word) and their complex coefficients. -/
structure Operator where
  route : Batch
  weights : List C
  nonempty : weights ≠ []
  shape : route.requestedWords.length = weights.length

abbrev Job := Operator × Nat

/-- Keys are immutable CQS identities. Handles index stored CPU planes,
    not keys. A new successful preparation supplies the storage premise. -/
structure World where
  current : Nat → Planes
  stored : Nat → Planes
  f64 : ∀ k, (current k).precision = .f64
  width : Nat → Nat
  re : ∀ k, (current k).re.length = 2 ^ width k
  im : ∀ k, (current k).im.length = 2 ^ width k
  account : Nat → PreparedAccounting.Owner
  limit : Nat

structure Effects (w : World) (E : Type) where
  preflight : Except E Unit
  release : Except E Unit
  prepare : Nat → Except E Nat
  prepared : ∀ k h, prepare k = .ok h → w.stored h = w.current k
  native : Except E Unit
  delivery : Except E Unit
  cleanup : Except E Unit
  wrap : Except E Unit
  badCount : E

variable {w : World} {E : Type}

def Valid (w : World) (s : Slot) : Prop :=
  s = {} ∨ ∃ k h, s = ⟨some k, some h⟩ ∧ w.stored h = w.current k

def expected (w : World) (j : Job) : C :=
  WeightedReduction.reference
    (j.1.route.requestedWords.map fun word =>
      (PauliReduction.term (w.current j.2).amplitude (List.range (2 ^ w.width j.2)) word, 0))
    j.1.weights

def call (x : Effects w E) (s : Slot) (j : Job) : PublicResult E :=
  let k := sourceOwner s.key j.2
  invoke w.limit false x.badCount x.preflight s k x.release (x.prepare k) w.account
    w.stored (nativeReply x.native x.delivery j.1.route) j.1.weights x.badCount x.cleanup x.wrap

def finishRow (x : Effects w E) (j : Job) (h : Nat) (actions : List Action) : PublicResult E :=
  match x.native.bind (fun _ => x.delivery) with
  | .error e => ⟨{}, actions ++ [.close h], .error e⟩
  | .ok _ => ⟨⟨some j.2, some h⟩, actions, x.wrap.map fun _ => expected w j⟩

def fresh (x : Effects w E) (j : Job) (actions : List Action) : PublicResult E :=
  let trace := actions ++ [.prepare j.2]
  match x.prepare j.2 with
  | .error e => ⟨{}, trace, .error e⟩
  | .ok h => finishRow x j h trace

def spec (x : Effects w E) (s : Slot) (j : Job) : PublicResult E :=
  match x.preflight with
  | .error e => ⟨s, [], .error e⟩
  | .ok _ =>
    match s.handle with
    | none => fresh x j []
    | some old =>
      if s.key = some j.2 then finishRow x j old []
      else match x.release with
        | .error e => ⟨{}, [.close old], .error e⟩
        | .ok _ => fresh x j [.close old]

private theorem borrowed (x : Effects w E) (j : Job) (h : Nat) (as : List Action)
    (owner : w.stored h = w.current j.2) :
    let s : Slot := ⟨some j.2, some h⟩
    let r := borrow w.limit s (w.account h)
      (nativeReply x.native x.delivery j.1.route (w.stored h)) j.1.weights
      x.badCount x.cleanup x.wrap
    PublicResult.mk r.slot (as ++ r.actions) r.value = finishRow x j h as := by
  intro s r
  have scores := scores_for_requested_words (w.current j.2) _ (w.re j.2) (w.im j.2) j.1.route
  have size : (exactScores (w.current j.2) j.1.route).length = j.1.weights.length := by
    simpa [scores] using j.1.shape
  obtain ⟨slot, actions, value⟩ := valid_handoff w.limit s (w.account h)
    (exactScores (w.current j.2) j.1.route) j.1.weights x.badCount x.cleanup x.wrap size
  cases hn : x.native <;> cases hd : x.delivery <;>
    simp only [r, owner, nativeReply, hn, hd, Except.map, finishRow, Except.bind,
      slot, actions, value, List.append_nil] <;>
    simp [expected, scores, Function.comp_def, s, borrow, weighted, values,
      PreparedEgress.publicResult, failed_borrow_keeps_primary, closeActions, Except.bind]

theorem row (x : Effects w E) (s : Slot) (j : Job) (valid : Valid w s) :
    call x s j = spec x s j := by
  cases hp : x.preflight with
  | error e => simp [call, invoke, hp, spec]
  | ok u =>
    cases u
    rcases valid with rfl | ⟨k, h, rfl, owner⟩
    · cases hf : x.prepare j.2 with
      | error e => simp [call, sourceOwner, invoke, hp, spec, fresh, acquire, sourceHit,
          detach, sourceDetach, hf, Except.toOption, closeActions]
      | ok a =>
        simpa [call, sourceOwner, invoke, hp, spec, fresh, acquire, sourceHit,
          detach, sourceDetach, hf, Except.toOption, closeActions] using
          borrowed x j a [.prepare j.2] (x.prepared _ _ hf)
    · by_cases same : k = j.2
      · subst k
        simpa [call, sourceOwner, invoke, hp, spec, same_identity_reuses, sourceHit] using
          borrowed x j h [] owner
      · cases hr : x.release with
        | error e =>
          simp [call, sourceOwner, invoke, hp, spec, same, hr, acquire, sourceHit,
            detach, sourceDetach, closeActions, Except.isOk, Except.toBool, Except.bind]
        | ok u =>
          cases hf : x.prepare j.2 with
          | error e =>
            simp [call, sourceOwner, invoke, hp, spec, same, hr, acquire, sourceHit,
              detach, sourceDetach, closeActions, Except.isOk, Except.toBool, Except.bind,
              fresh, hf, Except.toOption]
          | ok a =>
            simpa [call, sourceOwner, invoke, hp, spec, same, hr, acquire, sourceHit,
              detach, sourceDetach, closeActions, Except.isOk, Except.toBool, Except.bind,
              fresh, hf, Except.toOption] using
              borrowed x j a [.close h, .prepare j.2] (x.prepared _ _ hf)

private theorem retained (x : Effects w E) (s : Slot) (j : Job) (valid : Valid w s) :
    Valid w (spec x s j).slot ∧
      ∀ v, (spec x s j).value = .ok v → v = expected w j := by
  have finish (h : Nat) (as : List Action) (owner : w.stored h = w.current j.2) :
      Valid w (finishRow x j h as).slot ∧
        ∀ v, (finishRow x j h as).value = .ok v → v = expected w j := by
    have live : Valid w ⟨some j.2, some h⟩ := .inr ⟨_, _, rfl, owner⟩
    unfold finishRow
    split
    · exact ⟨.inl rfl, by simp⟩
    · exact ⟨live, by cases x.wrap <;> simp [Except.map]⟩
  have make (as : List Action) :
      Valid w (fresh x j as).slot ∧
        ∀ v, (fresh x j as).value = .ok v → v = expected w j := by
    unfold fresh
    split
    · exact ⟨.inl rfl, by simp⟩
    · exact finish _ _ (x.prepared _ _ ‹_›)
  unfold spec
  split
  · exact ⟨valid, by simp⟩
  · split
    · exact make _
    · split
      · rcases valid with rfl | ⟨k, h, rfl, owner⟩
        · contradiction
        · apply finish
          grind
      · split
        · exact ⟨.inl rfl, by simp⟩
        · exact make _

structure Output (E : Type) where
  slot : Slot
  visits : List (Job × List Action)
  value : Except E (List C)

abbrev Schedule (w : World) (E : Type) := Nat → Job → Slot → Effects w E

/-- The eager list comprehension, with the same owner passed to the next
    callback. Only successful callbacks enter the recursive branch. -/
def run (fx : Schedule w E) (i : Nat) (s : Slot) : List Job → Output E
  | [] => ⟨s, [], .ok []⟩
  | j :: js =>
    let r := call (fx i j s) s j
    let event := (j, r.actions)
    match r.value with
    | .error e => ⟨r.slot, [event], .error e⟩
    | .ok v =>
      let tail := run fx (i+1) r.slot js
      ⟨tail.slot, event :: tail.visits, tail.value.map (v :: ·)⟩

/-- Independent ordered result. Failure exposes the original error and
    exactly the visited prefix, including the failing row, with no suffix. -/
inductive Ordered (fx : Schedule w E) : Nat → Slot → List Job → Output E → Prop
  | nil : Ordered fx i s [] ⟨s, [], .ok []⟩
  | stop (step : spec (fx i j s) s j = ⟨next, actions, .error e⟩) :
      Ordered fx i s (j :: js) ⟨next, [(j, actions)], .error e⟩
  | cons (step : spec (fx i j s) s j = ⟨next, actions, .ok (expected w j)⟩)
      (rest : Ordered fx (i+1) next js tail) :
      Ordered fx i s (j :: js)
        ⟨tail.slot, (j, actions) :: tail.visits, tail.value.map (expected w j :: ·)⟩

theorem ordered (fx : Schedule w E) (js : List Job) (i : Nat) (s : Slot) (ok : Valid w s) :
    Ordered fx i s js (run fx i s js) ∧ Valid w (run fx i s js).slot := by
  induction js generalizing i s with
  | nil => exact ⟨.nil, ok⟩
  | cons j js ih =>
    obtain ⟨valid, value⟩ := retained (fx i j s) s j ok
    rw [run, row _ _ _ ok]
    cases eq : spec (fx i j s) s j with
    | mk next actions result =>
      rw [eq] at valid value
      cases result with
      | error e => exact ⟨.stop eq, valid⟩
      | ok v =>
        obtain rfl := value v rfl
        obtain ⟨rest, last⟩ := ih (i+1) next valid
        exact ⟨.cons eq rest, last⟩

theorem public_batch (fx : Schedule w E) (os : List Operator) (ss : List Nat)
    (admit : compatible os.length ss.length) (s : Slot) (ok : Valid w s) :
    ∃ js, sourcePairs os ss = .ok js ∧ js.length = max os.length ss.length ∧
      (∀ i, js[i]? = expectedAt os ss i) ∧
      Ordered fx 0 s js (run fx 0 s js) ∧ Valid w (run fx 0 s js).slot := by
  obtain ⟨js, pairs, size, positions⟩ := paired_positions os ss admit
  exact ⟨js, pairs, size, positions, ordered fx js 0 s ok⟩

#print axioms public_batch
end EstimatorBatch
