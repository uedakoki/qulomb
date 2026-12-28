import NativeDiscard
import CpuRaw
import CpuOutcomeHost
import Refinement
import CircuitOrderSpec

namespace CircuitCall
open PlanModel CircuitOrderSpec CpuRaw

-- A state relation may depend on the consumed prefix, e.g. for cumulative
-- error. Failure must agree exactly, including the request size in the error.
inductive Outcome {E : Type} (rel : S → T → Prop) : Except E S → Except E T → Prop
  | failed (e) : Outcome rel (.error e) (.error e)
  | returned {s t} : rel s t → Outcome rel (.ok s) (.ok t)

variable {G S T E : Type}

/-- Only the blocks in this plan need a local simulation. Neither a uniform
    error budget nor bitwise equality of fused and direct results is required. -/
theorem ordered (dispatch : S → Block G → Except E S) (gate : T → G → Except E T)
    (rel : List G → S → T → Prop) (blocks : List (Block G)) (front : List G)
    (s : S) (t : T) (start : rel front s t)
    (step : ∀ left b right, blocks = left ++ b :: right →
      ∀ a i, rel (front ++ left.flatMap Block.payload) a i →
        Outcome (rel (front ++ left.flatMap Block.payload ++ b.payload))
          (dispatch a b) (executeChecked gate b.payload i)) :
    Outcome (rel (front ++ blocks.flatMap Block.payload))
      (executeChecked dispatch blocks s) (executeChecked gate (blocks.flatMap Block.payload) t) := by
  induction blocks generalizing front s t with
  | nil => rw [List.flatMap_nil, List.append_nil]; exact .returned start
  | cons b bs ih =>
    have head := step [] b bs rfl s t (by simpa using start)
    simp only [List.flatMap_nil, List.append_nil] at head
    rw [List.flatMap_cons, checked_append]
    change Outcome _ ((dispatch s b).bind (executeChecked dispatch bs)) _
    generalize dispatch s b = x at head ⊢
    generalize executeChecked gate b.payload t = y at head ⊢
    cases head with
    | failed e => exact .failed e
    | returned h =>
      rw [← List.append_assoc]
      apply ih _ _ _ h
      intro left next right eq a i ha
      have localStep := step (b :: left) next right (by simp [eq]) a i
      simp only [List.flatMap_cons, List.append_assoc] at localStep ha ⊢
      exact localStep ha

-- On the direct path singleton blocks are a proof device only.
def route (policy : G → Family) (program : List G) : Payload → List (Block G)
  | .planned => Refinement.collect policy program
  | .original => program.map fun g => ⟨.otherBarrier, [g]⟩
  | .empty => []

theorem planned (policy : G → Family) (program : List G) (payload : Payload)
    (live : payload ≠ .empty)
    (dispatch : S → Block G → Except E S) (gate : T → G → Except E T)
    (rel : List G → S → T → Prop) (s : S) (t : T) (start : rel [] s t)
    (step : ∀ left b right, route policy program payload = left ++ b :: right →
      ∀ a i, rel (left.flatMap Block.payload) a i →
        Outcome (rel (left.flatMap Block.payload ++ b.payload))
          (dispatch a b) (executeChecked gate b.payload i)) :
    Outcome (rel program) (executeChecked dispatch (route policy program payload) s)
      (executeChecked gate program t) := by
  have h := ordered dispatch gate rel (route policy program payload) [] s t start
    (by simpa using step)
  have cover : (route policy program payload).flatMap Block.payload = program := by
    cases payload with
    | planned => rw [route, Refinement.collected, source_order]
    | original => simp [route, List.flatMap_map]
    | empty => contradiction
  simpa only [cover, List.nil_append] using h

-- The slot is scoped to one immutable circuit. A miss may fail before
-- replacement. A hit must ignore even a failing build and use today's input.
theorem invoke {K P I : Type} [DecidableEq K]
    (admit : HostSnapshot.Stage → Except E Unit) (old : HostSnapshot.Slot K P)
    (key : K) (build : Unit → Except E P) (current : I) (expected : P)
    (hit : ∀ p, old = some (key, p) → p = expected)
    (built : ∀ p, build () = .ok p → p = expected)
    (execute : P → I → Except E S) (spec : Except E T) (rel : S → T → Prop)
    (runOK : Outcome rel (execute expected current) spec) :
    let actual := HostSnapshot.invoke admit old key build current execute
    let ready := if old.map Prod.fst = some key then Except.ok () else (build ()).map fun _ => ()
    let prepare := (HostSnapshot.admission HostSnapshot.sourceAdmission admit).bind fun _ => ready
    actual.1 = (match prepare with | .error _ => old | .ok _ => some (key, expected)) ∧
      Outcome rel actual.2 (prepare.bind fun _ => spec) := by
  intro actual ready prepare
  cases ha : HostSnapshot.admission HostSnapshot.sourceAdmission admit with
  | error e =>
    simp [actual, HostSnapshot.invoke, ha, prepare, Except.bind]
    exact .failed e
  | ok =>
    cases old with
    | none =>
      cases hb : build () with
      | error e =>
        simp [actual, HostSnapshot.invoke, ha, HostSnapshot.cached, hb, prepare, ready,
          Except.bind, Except.map]
        exact .failed e
      | ok p =>
        simp [actual, HostSnapshot.invoke, ha, HostSnapshot.cached, hb, prepare, ready,
          Except.bind, Except.map, built p hb, runOK]
    | some entry =>
      obtain ⟨k, p⟩ := entry
      by_cases same : k = key
      · subst k
        simp [actual, HostSnapshot.invoke, ha, HostSnapshot.cached, prepare, ready,
          Except.bind, hit p rfl, runOK]
      · cases hb : build () with
        | error e =>
          simp [actual, HostSnapshot.invoke, ha, HostSnapshot.cached, hb, prepare, ready,
            Except.bind, Except.map, same, HostSnapshot.sourceClearsBeforeBuild]
          exact .failed e
        | ok q =>
          simp [actual, HostSnapshot.invoke, ha, HostSnapshot.cached, hb, prepare, ready,
            Except.bind, Except.map, same, built q hb, runOK]

-- The same terminal relation supports a fallible public conversion or
-- continuation. Neither is applied to a partial state on failure.
theorem finish {A B : Type} {s : Except E S} {t : Except E T} {rel : S → T → Prop}
    (h : Outcome rel s t) (publish : S → Except E A) (observe : T → Except E B)
    (post : A → B → Prop)
    (ok : ∀ a i, rel a i → Outcome post (publish a) (observe i)) :
    Outcome post (s.bind publish) (t.bind observe) := by
  cases h with
  | failed e => exact .failed e
  | returned h => exact ok _ _ h

/-- The selected payload is consumed after the current request's checks.
    Precision is that of the materialized input. A rejected request has
    no obligation to provide a successful numerical step. -/
theorem cpu (policy : G → Family) (program : List G) (fusion : Bool)
    (p : Precision) (checks : Stage → Except E Unit) (input zero : S) (ideal : T)
    (invalid : E) (dispatch : Precision → S → Block G → Except E S)
    (gate : T → G → Except E T) (rel : List G → S → T → Prop)
    (start : rel [] input ideal)
    (step : preflight checks [.resource, .width, .input] = .ok () →
      ∀ left b right, route policy program (if fusion then .planned else .original) =
        left ++ b :: right →
      ∀ a i, rel (left.flatMap Block.payload) a i →
        Outcome (rel (left.flatMap Block.payload ++ b.payload))
          (dispatch p a b) (executeChecked gate b.payload i)) :
    Outcome (rel program)
      (sourceRun (if fusion then .sequential else .direct) checks
        (fun which => match which with | .invocation => input | .zero => zero) (fun _ => p)
        (fun q payload => executeChecked (dispatch q) (route policy program payload)) invalid)
      ((preflight checks [.resource, .width, .input]).bind fun _ =>
        executeChecked gate program ideal) := by
  rw [cpu_raw_refines]
  unfold run
  cases h : preflight checks [.resource, .width, .input] with
  | error e => exact .failed e
  | ok =>
    have ok := planned policy program (if fusion then .planned else .original)
      (by cases fusion <;> simp) (dispatch p) gate rel input ideal start (step h)
    cases fusion <;> exact ok

-- The CPU wrapper discards the successful state only. Its inner call is
-- still required to execute, including when no host amplitudes are returned.
theorem discard {s : Except E S} {t : Except E T} {rel : S → T → Prop}
    (h : Outcome rel s t) : sourceDiscard s = t.map (fun _ => ()) := by
  cases h <;> rfl

/-- Size the allocation from the specification and relate every returned
    coordinate. Equal plane lengths rule out silent zip truncation. -/
theorem publish {A F : Type} {raw : Except E (List A × List A)} {ideal : Except E T}
    (size width : Nat) (coordinate : T → Nat → A × A → Prop)
    (reserve : Nat → Except E Unit) (translate : E → F)
    (h : Outcome (fun planes t => planes.1.length = size ∧ planes.2.length = size ∧
      ∀ i, i < size → ∀ (r : i < planes.1.length) (j : i < planes.2.length), coordinate t i
        (planes.1[i]'r, planes.2[i]'j)) raw ideal) :
    Outcome (fun result t => result.length = size ∧
      ∀ i, i < size → ∃ value, result[i]? = some value ∧ coordinate t i value)
      (RawPublication.sourcePublish (.ok ()) (fun _ => raw) reserve width translate)
      ((ideal.bind fun t => (reserve (size * width)).map fun _ => t).mapError translate) := by
  cases h with
  | failed e => exact .failed (translate e)
  | @returned planes t ok =>
    obtain ⟨re, im⟩ := planes
    obtain ⟨hr, hi, atIndex⟩ := ok
    change re.length = size at hr
    change im.length = size at hi
    simp only [RawPublication.sourcePublish, hr, Except.bind]
    cases alloc : reserve (size * width) with
    | error e => exact .failed (translate e)
    | ok =>
      apply Outcome.returned
      simp only [HostStateNumbers.sourceAmp, List.length_zipWith, hr, hi, Nat.min_self, true_and]
      intro i hlt
      exact ⟨_, List.getElem?_eq_getElem (by simp [hr, hi, hlt]), by
        rw [List.getElem_zipWith]
        exact atIndex i hlt (by simpa [hr]) (by simpa [hi])⟩

#print axioms discard
#print axioms planned
#print axioms invoke
#print axioms cpu
#print axioms finish
#print axioms publish
end CircuitCall
