namespace ParametricOverlap

private def failure (bind : P → Except E A) (param : P) : Option E :=
  match bind param with
  | .ok _ => none
  | .error e => some e

private def output (bind : P → Except E A) (param : P) : Option A :=
  match bind param with
  | .ok result => some result
  | .error _ => none

private theorem binding_fold (bind : P → Except E A) (params : List P) :
    params.mapM bind =
      match params.findSome? (failure bind) with
      | some e => .error e
      | none => .ok (params.filterMap (output bind)) := by
  induction params with
  | nil => rfl
  | cons param rest ih =>
    simp only [List.mapM_cons, List.findSome?_cons, List.filterMap_cons]
    rw [ih]
    cases h : bind param <;> cases hl : rest.findSome? (failure bind) <;>
      simp_all [failure, output] <;> rfl

/-- Every ket row is bound first, then every bra row. A binding failure
    prevents the base callback, even when that callback would itself reject. -/
theorem binding_failure_or_handoff
    (ket : K → Except E A) (bra : B → Except E D)
    (base : List A → List D → List W → Except E R)
    (ks : List K) (bs : List B) (weights : List W) :
    sourceBindCall ket bra base ks bs weights =
      match ks.findSome? (failure ket), bs.findSome? (failure bra) with
      | some e, _ => .error e
      | none, some e => .error e
      | none, none => base (ks.filterMap (output ket)) (bs.filterMap (output bra)) weights := by
  unfold sourceBindCall
  rw [binding_fold, binding_fold]
  cases hk : ks.findSome? (failure ket) <;> cases hb : bs.findSome? (failure bra) <;>
    simp_all <;> rfl

private theorem bind_success (bind : P → Except E A) (f : P → A) (ps : List P)
    (ok : ∀ p ∈ ps, bind p = .ok (f p)) :
    ps.mapM bind = .ok (ps.map f) := by
  induction ps with
  | nil => rfl
  | cons p rest ih =>
    rw [List.mapM_cons, ok p (by simp), ih (fun p h => ok p (by simp [h]))]
    rfl

theorem bound_at (f : P → A) (inputs : List P) (i : Nat) :
    (inputs.map f)[i]? = inputs[i]?.map f := List.getElem?_map

-- Only formed for a base call that has passed Overlap.accepted_iff.
def overlapJobs
    (ket : A → Except E (List Overlap.C)) (bra : D → Except E (List Overlap.C))
    (left : List A) (right : List D) (weights : List Overlap.C) : List (Overlap.Job E) :=
  ((left.zip right).zip weights).map
    (fun row => (ket row.1.1, bra row.1.2, row.2))

/-- The exact previously proved weighted overlap loop consumes the bound
    states in their original positions; weights are not mapped or recycled. -/
theorem weighted_bound_handoff
    (ket : K → Except E A) (bra : B → Except E D)
    (ks : List K) (bs : List B) (weights : List Overlap.C)
    (boundKet : K → A) (boundBra : B → D)
    (okKet : ∀ p ∈ ks, ket p = .ok (boundKet p))
    (okBra : ∀ p ∈ bs, bra p = .ok (boundBra p))
    (evaluateKet : A → Except E (List Overlap.C))
    (evaluateBra : D → Except E (List Overlap.C)) :
    sourceBindCall ket bra
        (fun left right ws => Overlap.pyLoop
          (overlapJobs evaluateKet evaluateBra left right ws) (0, 0)) ks bs weights =
      Overlap.pyLoop (overlapJobs evaluateKet evaluateBra
        (ks.map boundKet) (bs.map boundBra) weights) (0, 0) := by
  unfold sourceBindCall
  rw [bind_success ket boundKet ks okKet, bind_success bra boundBra bs okBra]
  rfl

-- Independent state binding applies the original point to the original
-- state, not a point such as its reversal supplied by the source model.
def originalBind (owner : Owner V) (bind : List P → Except E C)
    (construct : Owner V → C → Except E Unit) (point : List P) : Except E (Bound V C) :=
  match bind point with
  | .error e => .error e
  | .ok circuit =>
    match construct owner circuit with
    | .error e => .error e
    | .ok _ => .ok ⟨owner, circuit⟩

private theorem original_point (owner : Owner V) (bind : List P → Except E C)
    (construct : Owner V → C → Except E Unit) (point : List P) :
    sourceStateBind bind construct point owner = originalBind owner bind construct point := by
  cases owner with
  | circuit width =>
    cases bound : bind point with
    | error e => simp [sourceStateBind, originalBind, Except.bind, bound]
    | ok circuit =>
      cases made : construct (.circuit width) circuit <;>
        simp [sourceStateBind, originalBind, Except.bind, Except.map, bound, made]
  | vector width initial =>
    cases bound : bind point with
    | error e => simp [sourceStateBind, originalBind, Except.bind, bound]
    | ok circuit =>
      cases made : construct (.vector width initial) circuit <;>
        simp [sourceStateBind, originalBind, Except.bind, Except.map, bound, made]

def Bound.width (state : Bound V C) : Nat :=
  match state.owner with
  | .circuit n | .vector n _ => n

-- The binders return supported concrete state constructors. Their widths
-- are checked in pair order, across the entire batch before raw evaluation.
def widthError (mismatch : Nat → Nat → E)
    (left right : List (Bound V C)) : Option E :=
  (left.zip right).findSome? (fun (a, b) =>
    if a.width = b.width then none else some (mismatch a.width b.width))

def checkedWeighted (badLength : E) (badWidth : Nat → Nat → E)
    (ket bra : Bound V C → Except E (List Overlap.C))
    (left right : List (Bound V C)) (weights : List Overlap.C) : Except E Overlap.C :=
  if left.length = right.length ∧ left.length = weights.length then
    match widthError badWidth left right with
    | some e => .error e
    | none => Overlap.pyLoop (overlapJobs ket bra left right weights) (0, 0)
  else .error badLength

-- Independent head-to-head reference: never obtain the requested weights
-- or first width rejection from the projected zip-based jobs/check.
private def firstWidthMismatch (mismatch : Nat → Nat → E) :
    List (Bound V C) → List (Bound V C) → Option E
  | a :: left, b :: right =>
    if a.width ≠ b.width then some (mismatch a.width b.width)
    else firstWidthMismatch mismatch left right
  | _, _ => none

private theorem width_matches (mismatch : Nat → Nat → E)
    (left right : List (Bound V C)) :
    widthError mismatch left right = firstWidthMismatch mismatch left right := by
  induction left generalizing right with
  | nil => cases right <;> rfl
  | cons a left ih =>
    cases right with
    | nil => rfl
    | cons b right =>
      by_cases same : a.width = b.width <;>
        simp [widthError, firstWidthMismatch, same, ← ih right]

private def originalJobs (ket bra : Bound V C → Except E (List Overlap.C)) :
    List (Bound V C) → List (Bound V C) → List Overlap.C → List (Overlap.Job E)
  | a :: left, b :: right, weight :: weights =>
    (ket a, bra b, weight) :: originalJobs ket bra left right weights
  | _, _, _ => []

private theorem jobs_match (ket bra : Bound V C → Except E (List Overlap.C))
    (left right : List (Bound V C)) (weights : List Overlap.C) :
    overlapJobs ket bra left right weights = originalJobs ket bra left right weights := by
  induction left generalizing right weights with
  | nil => cases right <;> cases weights <;> rfl
  | cons a left ih =>
    cases right <;> cases weights <;> simp [overlapJobs, originalJobs] at ih ⊢
    exact ih _ _

-- Reuse the independent exact conjugate-overlap law. The first leaf
-- failure wins; successful rows carry their original complex weights.
def referenceWeighted (badLength : E) (badWidth : Nat → Nat → E)
    (ket bra : Bound V C → Except E (List Overlap.C))
    (left right : List (Bound V C)) (weights : List Overlap.C) : Except E Overlap.C :=
  if left.length ≠ right.length ∨ left.length ≠ weights.length then .error badLength
  else match firstWidthMismatch badWidth left right with
  | some e => .error e
  | none =>
    let jobs := originalJobs ket bra left right weights
    match (jobs.flatMap (fun j => [j.1, j.2.1])).findSome? Overlap.failure with
    | some e => .error e
    | none =>
      let rows := jobs.filterMap Overlap.goodRow
      .ok ((rows.map (fun r => r.2.1 * Overlap.reference r.1)).sum,
        (rows.map (fun r => r.2.2 * Overlap.reference r.1)).sum)

theorem checked_weighted_result (badLength : E) (badWidth : Nat → Nat → E)
    (ket bra : Bound V C → Except E (List Overlap.C))
    (left right : List (Bound V C)) (weights : List Overlap.C) :
    checkedWeighted badLength badWidth ket bra left right weights =
      referenceWeighted badLength badWidth ket bra left right weights := by
  unfold checkedWeighted referenceWeighted
  by_cases shape : left.length = right.length ∧ left.length = weights.length
  · have fits : ¬(left.length ≠ right.length ∨ left.length ≠ weights.length) := by
      intro wrong
      exact wrong.elim (fun h => h shape.1) (fun h => h shape.2)
    rw [ite_eq_left shape, ite_eq_right fits]
    rw [← width_matches]
    cases widthError badWidth left right with
    | some e => rfl
    | none =>
      rw [jobs_match]
      simp only [Overlap.first_error_or_weighted, Overlap.weighted, Rat.zero_add]
  · have wrong : left.length ≠ right.length ∨ left.length ≠ weights.length := by
      by_cases samePair : left.length = right.length
      · exact Or.inr (fun eq => shape ⟨samePair, eq⟩)
      · exact Or.inl samePair
    rw [ite_eq_right shape, ite_eq_left wrong]

-- One public helper invocation, with its supplied callback the verified
-- public Qulomb weighted estimator (not a new factory).
theorem public_parametric_weighted
    (leftOwner rightOwner : Owner V) (ketBind braBind : List P → Except E C)
    (ketConstruct braConstruct : Owner V → C → Except E Unit)
    (ks bs : List (List P)) (weights : List Overlap.C)
    (badLength : E) (badWidth : Nat → Nat → E)
    (ket bra : Bound V C → Except E (List Overlap.C)) :
    let kb := originalBind leftOwner ketBind ketConstruct
    let bb := originalBind rightOwner braBind braConstruct
    sourceBindCall (fun point => sourceStateBind ketBind ketConstruct point leftOwner)
        (fun point => sourceStateBind braBind braConstruct point rightOwner)
        (fun left right ws =>
          (checkedWeighted badLength badWidth ket bra left right ws).map sourceEstimate)
        ks bs weights =
      match ks.findSome? (failure kb), bs.findSome? (failure bb) with
      | some e, _ => .error e
      | none, some e => .error e
      | none, none =>
        (referenceWeighted badLength badWidth ket bra
          (ks.filterMap (output kb)) (bs.filterMap (output bb)) weights).map
            (fun value => (value, 0)) := by
  simp only [original_point, binding_failure_or_handoff]
  cases ks.findSome? (failure (originalBind leftOwner ketBind ketConstruct)) <;>
    cases bs.findSome? (failure (originalBind rightOwner braBind braConstruct)) <;>
    first | rfl | rw [checked_weighted_result]; rfl

-- The ordinary gate must demand both projections of the actual constructor,
-- with the original point, rather than just the new theorem's name.
example (bind : List P → Except E C) (construct : Owner V → C → Except E Unit)
    (point : List P) (width : Nat) (initial : V) :
    sourceStateBind bind construct point (.circuit width) =
      ((bind point).bind fun circuit =>
        (construct (.circuit width) circuit).map fun _ => ⟨.circuit width, circuit⟩) ∧
    sourceStateBind bind construct point (.vector width initial) =
      ((bind point).bind fun circuit =>
        (construct (.vector width initial) circuit).map fun _ => ⟨.vector width initial, circuit⟩) :=
  ⟨rfl, rfl⟩

-- Consume the full independent public contract in the ordinary gate.
-- A named theorem alone cannot enforce the original carrier and failure.
example
    (leftOwner rightOwner : Owner V) (ketBind braBind : List P → Except E C)
    (ketConstruct braConstruct : Owner V → C → Except E Unit)
    (ks bs : List (List P)) (weights : List Overlap.C)
    (badLength : E) (badWidth : Nat → Nat → E)
    (ket bra : Bound V C → Except E (List Overlap.C)) :
    let kb := originalBind leftOwner ketBind ketConstruct
    let bb := originalBind rightOwner braBind braConstruct
    sourceBindCall (fun point => sourceStateBind ketBind ketConstruct point leftOwner)
        (fun point => sourceStateBind braBind braConstruct point rightOwner)
        (fun left right ws =>
          (checkedWeighted badLength badWidth ket bra left right ws).map sourceEstimate)
        ks bs weights =
      match ks.findSome? (failure kb), bs.findSome? (failure bb) with
      | some e, _ => .error e
      | none, some e => .error e
      | none, none =>
        (referenceWeighted badLength badWidth ket bra
          (ks.filterMap (output kb)) (bs.filterMap (output bb)) weights).map
            (fun value => (value, 0)) :=
  public_parametric_weighted leftOwner rightOwner ketBind braBind ketConstruct braConstruct
    ks bs weights badLength badWidth ket bra

#print axioms public_parametric_weighted
#print axioms checked_weighted_result

end ParametricOverlap

namespace ParametricOverlap
open Overlap InitialStateHandoff

-- Only the admitted ordinary routes. A generation is a call ordinal within
-- this invocation, never an address. E retains the entire public exception.
inductive Route where
  | cpu (precision : Precision) | metal | cuda

def precision : Route → Precision
  | .cpu p => p
  | .metal | .cuda => .f32

inductive Fault (E : Type) where
  | lengths | unsupported | width (ket bra : Nat) | raised (exception : E)

abbrev State (G : Type) := Bound (List C) (List G)
abbrev Input (G : Type) := Option (State G)
abbrev Wave (n : Nat) := Fin (2^n) → C

structure Request (G : Type) where
  route : Route
  generation : Nat
  state : State G

-- Local contracts: pointwise dtype selection, one translated gate action
-- and fallible operations. No callback can supply a replacement output.
structure Runtime (G H E : Type) where
  cast : Precision → Rat → Rat
  builder : Request G → Except E Unit
  translate : Request G → Nat × G → Except E (Option H)
  snapshot : Request G → List H → Except E Unit
  simulator : Request G → Option (List C) → Except E Unit
  shapeError : Request G → Nat → E
  admit : Request G → Option (List C) → Except E Unit
  plan : Request G → List H → Except E Unit
  gate : (q : Request G) → Wave q.state.width → H → Except E (Wave q.state.width)
  phase : Request G → List C → Phase → Except E Unit
  reserve : Request G → Nat → Except E Unit
  box : Request G → List C → Except E Unit
  wrap : Request G → Except E Unit
  copy : Request G → List C → Except E Unit

def initial (rt : Runtime G H E) (q : Request G) : Option (List C) :=
  match q.state.owner with
  | .circuit _ => none
  | .vector _ v => some (sourceRoundtrip (rt.cast (precision q.route)) id v)

def represented (rt : Runtime G H E) (q : Request G) : Option (List C) :=
  match q.state.owner with
  | .circuit _ => none
  | .vector _ v =>
    let f := rt.cast (precision q.route)
    some (v.map fun z => (f z.1, f z.2))

theorem cast_input (rt : Runtime G H E) (q : Request G) : initial rt q = represented rt q := by
  unfold initial represented
  cases q.state.owner with
  | circuit => rfl
  | vector n v =>
    simp only [Option.some.injEq]
    apply List.ext_getElem?
    intro i
    rw [roundtrip_components, List.getElem?_map]
    rfl

-- Admission of an array is for its exact extent. A malformed input cannot
-- acquire zero padding, even with a permissive norm or allocator callback.
def start (rt : Runtime G H E) (q : Request G) :
    Option (List C) → Except E (Wave q.state.width)
  | none => .ok fun i => if i.val = 0 then (1, 0) else (0, 0)
  | some xs =>
    if h : xs.length = 2^q.state.width then .ok fun i => xs[i.val]'(by rw [h]; exact i.isLt)
    else .error (rt.shapeError q xs.length)

def applyCircuit (rt : Runtime G H E) (q : Request G) (input : Option (List C))
    (gates : List H) : Except E (Wave q.state.width) := do
  rt.snapshot q gates
  rt.simulator q input
  let v ← start rt q input
  rt.admit q input
  rt.plan q gates
  gates.foldlM (rt.gate q) v

def execute (rt : Runtime G H E) (q : Request G) : Except E (Wave q.state.width) := do
  rt.builder q
  ConcreteCircuit.sourceFinish (rt.translate q) (applyCircuit rt q (initial rt q)) q.state.circuit

-- The original owner determines the basis or the exact represented array.
def initialWave (rt : Runtime G H E) (q : Request G) : Except E (Wave q.state.width) :=
  match represented rt q with
  | none => .ok fun i => if i.val = 0 then (1, 0) else (0, 0)
  | some xs =>
    if h : xs.length = 2^q.state.width then .ok fun i => xs[i.val]'(by rw [h]; exact i.isLt)
    else .error (rt.shapeError q xs.length)

def ordered (rt : Runtime G H E) (q : Request G) :
    List H → Wave q.state.width → Except E (Wave q.state.width)
  | [], v => .ok v
  | g :: gs, v => do ordered rt q gs (← rt.gate q v g)

private theorem gate_order (rt : Runtime G H E) (q : Request G) (gs : List H)
    (v : Wave q.state.width) : gs.foldlM (rt.gate q) v = ordered rt q gs v := by
  induction gs generalizing v with
  | nil => rfl
  | cons g gs ih => simp only [List.foldlM_cons, ordered, ih]

-- Enumerate the attached circuit once, retaining only successfully emitted
-- gates. A validated identity emits none. A rejected gate stops the build.
def action (rt : Runtime G H E) (q : Request G) : Except E (Wave q.state.width) := do
  rt.builder q
  let items := q.state.circuit.zipIdx.map Prod.swap
  match items.findSome? (failure (rt.translate q)) with
  | some e => .error e
  | none =>
    let gates := (items.filterMap (output (rt.translate q))).filterMap id
    rt.snapshot q gates
    rt.simulator q (represented rt q)
    let v ← initialWave rt q
    rt.admit q (represented rt q)
    rt.plan q gates
    ordered rt q gates v

theorem same_action (rt : Runtime G H E) (q : Request G) : execute rt q = action rt q := by
  unfold execute ConcreteCircuit.sourceFinish ConcreteCircuit.sourceLoop action
  have init : start rt q (represented rt q) = initialWave rt q := by
    unfold initialWave
    cases represented rt q <;> rfl
  unfold applyCircuit
  rw [← init]
  simp only [cast_input, binding_fold, gate_order]
  cases rt.builder q with
  | error => rfl
  | ok =>
    simp only [Bind.bind, Except.bind]
    cases (q.state.circuit.zipIdx.map Prod.swap).findSome? (failure (rt.translate q)) <;> rfl

def phases : Route → List Phase
  | .cpu _ => []
  | .metal => sourceMetal
  | .cuda => sourceCuda

def required : Route → List Phase
  | .cpu _ => []
  | .metal => [.sync, .readReal, .readImag, .decodeReal, .decodeImag]
  | .cuda => [.sync, .readReal, .readImag, .decodeReal, .decodeImag, .finite, .mass]

def bytes (r : Route) := if precision r = .f32 then 8 else 16

def handles : Route → List Bool
  | .cpu _ => [false, true]
  | .metal => HostStateNumbers.sourceMetalPlanes
  | .cuda => HostStateNumbers.sourceCudaPlanes

private theorem handle_order (r : Route) : handles r = [false, true] := by
  cases r with
  | cpu => rfl
  | metal => exact HostStateNumbers.metal_cuda_route_order.1
  | cuda => exact HostStateNumbers.metal_cuda_route_order.2

def selected (xs : List C) (order : List Bool) : List Rat × List Rat :=
  let plane := fun imag => xs.map (if imag = true then Prod.snd else Prod.fst)
  (plane (order[0]?.getD true), plane (order[1]?.getD false))

private theorem ordered_planes (xs : List C) :
    selected xs [false, true] = (xs.map Prod.fst, xs.map Prod.snd) := rfl

def readPlanes (rt : Runtime G H E) (q : Request G) (v : Wave q.state.width) :
    Except E (List Rat × List Rat) := do
  let xs := List.ofFn v
  let _ ← (phases q.route).mapM (rt.phase q xs)
  pure (selected xs (handles q.route))

def evaluate (rt : Runtime G H E) (q : Request G) : Except E (Nat × List C) := do
  let raw := RawPublication.sourcePublish (execute rt q) (readPlanes rt q)
    (rt.reserve q) (bytes q.route) id
  let native ← HostStateNumbers.sourceReturnedNative
    (fun xs => (rt.box q xs).map fun _ => (q.generation, xs))
    (fun _ => rt.wrap q) raw
  rt.copy q native.2
  pure (native.1, OverlapHandoff.sourceVector native.2)

-- Read the mathematically indexed result directly. No zip, owner selection,
-- or repaired vector occurs in the specification.
def expected (rt : Runtime G H E) (q : Request G) : Except E (Nat × List C) := do
  let v ← action rt q
  let xs := List.ofFn v
  match (required q.route).findSome? (failure (rt.phase q xs)) with
  | some e => .error e
  | none =>
    rt.reserve q (2^q.state.width * bytes q.route)
    rt.box q xs
    rt.wrap q
    rt.copy q xs
    pure (q.generation, xs)

private theorem planes (xs : List C) :
    HostStateNumbers.sourceAmp (xs.map Prod.fst) (xs.map Prod.snd) = xs := by
  induction xs <;> simp_all [HostStateNumbers.sourceAmp]

theorem read_order (r : Route) : phases r = required r := by cases r <;> rfl

theorem same_evaluation (rt : Runtime G H E) (q : Request G) :
    evaluate rt q = expected rt q := by
  unfold evaluate expected RawPublication.sourcePublish readPlanes
  simp only [read_order, handle_order, ordered_planes, binding_fold, ← same_action]
  cases hx : execute rt q with
  | error e => rfl
  | ok v =>
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure]
    cases hf : (required q.route).findSome? (failure (rt.phase q (List.ofFn v))) with
    | some e => rfl
    | none =>
      simp only [HostStateNumbers.sourceReturnedNative, Bind.bind, Except.bind,
        Pure.pure, Except.pure, List.length_map, List.length_ofFn, id_eq, planes]
      cases hr : rt.reserve q (2^q.state.width * bytes q.route) with
      | error e => rfl
      | ok u =>
        cases u
        simp only
        cases rt.box q (List.ofFn v) <;> cases rt.wrap q <;> rfl

theorem full_output (rt : Runtime G H E) (q : Request G) (owner : Nat) (xs : List C)
    (ok : evaluate rt q = .ok (owner, xs)) :
    owner = q.generation ∧ xs.length = 2^q.state.width ∧
      ∃ v, action rt q = .ok v ∧ ∀ i : Fin (2^q.state.width), xs[i.val]? = some (v i) := by
  rw [same_evaluation] at ok
  unfold expected at ok
  cases ha : action rt q with
  | error => simp [ha, Bind.bind, Except.bind] at ok
  | ok v =>
    simp only [ha, Bind.bind, Except.bind, Pure.pure, Except.pure] at ok
    split at ok <;> try contradiction
    repeat' first | split at ok | contradiction
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj ok)
    exact ⟨rfl, List.length_ofFn, v, rfl, fun i => by simp [i.isLt]⟩

theorem same_pair (k b : List C) : sourceScore k b = reference (b.zip k) :=
  single _

#print axioms same_action
#print axioms full_output
#print axioms same_evaluation
#print axioms same_pair

abbrev Log (G : Type) := List (Nat × Input G)
abbrev Result (G E A : Type) := Log G × Except (Fault E) A

def checkPair (pair : Input G × Input G) : Option (Fault E) :=
  match pair with
  | (some k, some b) =>
    if k.width = b.width then none else some (.width k.width b.width)
  | _ => some .unsupported

def preflight (ks bs : List (Input G)) (ws : List C) : Option (Fault E) :=
  sourcePreflight .lengths checkPair ks bs ws

-- Independent, leftmost rejection, after all three lengths have been checked.
def reject : List (Input G) → List (Input G) → Option (Fault E)
  | none :: _, _ :: _ | _ :: _, none :: _ => some .unsupported
  | some k :: ks, some b :: bs =>
    if k.width ≠ b.width then some (.width k.width b.width) else reject ks bs
  | _, _ => none

def refusal (ks bs : List (Input G)) (ws : List C) : Option (Fault E) :=
  if ks.length ≠ bs.length ∨ ks.length ≠ ws.length then some .lengths else reject ks bs

theorem validated (ks bs : List (Input G)) (ws : List C) :
    preflight (E := E) ks bs ws = refusal ks bs ws := by
  have walk : (ks.zip bs).findSome? (checkPair (E := E)) = reject ks bs := by
    induction ks generalizing bs with
    | nil => cases bs <;> rfl
    | cons k ks ih =>
      cases bs with
      | nil => cases k <;> rfl
      | cons b bs =>
        cases k <;> cases b <;> try rfl
        simp only [List.zip_cons_cons, List.findSome?_cons, checkPair, reject, ih]
        split <;> simp_all
  unfold preflight sourcePreflight refusal
  rw [walk]
  split <;> split <;> grind

def call (run : Request G → Except E (Nat × List C)) (r : Route) (i : Nat) :
    Input G → Except (Fault E) (List C)
  | none => .error .unsupported
  | some s => match run ⟨r, i, s⟩ with
    | .error e => .error (.raised e)
    | .ok (_, xs) => .ok xs

-- A trace records exactly the reached _evaluate calls, including a failed one.
def pair (run : Request G → Except E (Nat × List C)) (score : List C → List C → Rat)
    (r : Route) (i : Nat) (k b : Input G) : Result G E Rat :=
  match call run r i k with
  | .error e => ([(i, k)], .error e)
  | .ok x =>
    let seen := [(i, k), (i+1, b)]
    match call run r (i+1) b with
    | .error e => (seen, .error e)
    | .ok y => (seen, .ok (score x y))

def measured (rt : Runtime G H E) (r : Route) (i : Nat) (k b : Input G) : Result G E Rat :=
  sourceVisit (call (evaluate rt) r) i k b
def ideal (rt : Runtime G H E) := pair (expected rt) (fun x y => reference (y.zip x))

theorem measured_eq (rt : Runtime G H E) : measured rt = ideal rt := by
  funext r i k b
  unfold measured ideal pair sourceVisit
  rw [show evaluate rt = expected rt from funext (same_evaluation rt)]
  cases call (expected rt) r i k <;> cases call (expected rt) r (i+1) b <;>
    simp [same_pair, Except.map]

-- The generation tags must come from these two successful calls. In
-- particular, equal payloads or a repeated input cannot collapse the pair.
theorem actual_pair (rt : Runtime G H E) (r : Route) (i : Nat) (k b : State G)
    (same : k.width = b.width) (a d : Nat) (x y : List C)
    (ket : evaluate rt ⟨r, i, k⟩ = .ok (a, x))
    (bra : evaluate rt ⟨r, i+1, b⟩ = .ok (d, y)) :
    a = i ∧ d = i+1 ∧ a ≠ d ∧ (y.zip x).length = 2^k.width ∧
    measured rt r i (some k) (some b) =
      ([(i, some k), (i+1, some b)], .ok (reference (y.zip x))) := by
  obtain ⟨ha, hx, _⟩ := full_output rt _ _ _ ket
  obtain ⟨hd, hy, _⟩ := full_output rt _ _ _ bra
  refine ⟨ha, hd, ?_, no_truncation k.width hx ?_, ?_⟩
  · change a = i at ha
    change d = i+1 at hd
    omega
  · rw [same]
    exact hy
  · simp [measured, sourceVisit, call, ket, bra, Except.map, same_pair]

#print axioms actual_pair

def publish (f : A → B) (result : Result G E A) : Result G E B :=
  (result.1, result.2.map f)

def publicSingle (rt : Runtime G H E) (r : Route) (k b : Input G) : Result G E (Rat × Rat) :=
  match checkPair (k, b) with
  | some e => ([], .error e)
  | none => publish sourceEstimate (measured rt r 0 k b)

theorem single_result (rt : Runtime G H E) (r : Route) (k b : Input G) :
    publicSingle rt r k b =
      match reject [k] [b] with
      | some e => ([], .error e)
      | none => publish (fun v => (v, 0)) (ideal rt r 0 k b) := by
  unfold publicSingle
  rw [measured_eq]
  cases k <;> cases b <;> try rfl
  simp only [checkPair, reject]
  unfold sourceEstimate
  split <;> simp_all

abbrev Row (G : Type) := (Input G × Input G) × C

def loop (rt : Runtime G H E) (r : Route) : List (Row G) → Nat → C → Result G E C
  | [], _, z => ([], .ok z)
  | ((k, b), w) :: rest, i, z =>
    match measured rt r i k b with
    | (seen, .error e) => (seen, .error e)
    | (seen, .ok p) =>
      let tail := loop rt r rest (i+2) (add z (ScalarAngle.scale p w))
      (seen ++ tail.1, tail.2)

-- Right-associated exact component sums over the original three lists.
-- The first rejection discards the entire sum, even for zero-weight rows.
def sumAt (rt : Runtime G H E) (r : Route) :
    List (Input G) → List (Input G) → List C → Nat → Result G E C
  | k :: ks, b :: bs, w :: ws, i =>
    match ideal rt r i k b with
    | (seen, .error e) => (seen, .error e)
    | (seen, .ok p) =>
      let tail := sumAt rt r ks bs ws (i+2)
      (seen ++ tail.1, tail.2.map fun t => (w.1*p + t.1, w.2*p + t.2))
  | _, _, _, _ => ([], .ok (0, 0))

private theorem loop_sum (rt : Runtime G H E) (r : Route)
    (ks bs : List (Input G)) (ws : List C) (i : Nat) (z : C) :
    loop rt r ((ks.zip bs).zip ws) i z = publish (add z) (sumAt rt r ks bs ws i) := by
  induction ks generalizing bs ws i z with
  | nil => cases bs <;> cases ws <;> simp [loop, sumAt, publish, Except.map, add, Rat.add_zero]
  | cons k ks ih =>
    cases bs with
    | nil => cases ws <;> simp [loop, sumAt, publish, Except.map, add, Rat.add_zero]
    | cons b bs =>
      cases ws with
      | nil => simp [loop, sumAt, publish, Except.map, add, Rat.add_zero]
      | cons w ws =>
        simp only [List.zip_cons_cons, loop, sumAt, measured_eq, ih]
        obtain ⟨seen, result⟩ := ideal rt r i k b
        cases result with
        | error => rfl
        | ok p =>
          obtain ⟨later, rest⟩ := sumAt rt r ks bs ws (i+2)
          cases rest <;> simp [publish, Except.map, add, ScalarAngle.scale] <;> grind

def publicBatch (rt : Runtime G H E) (r : Route) (ks bs : List (Input G)) (ws : List C) :
    Result G E (C × Rat) :=
  match preflight ks bs ws with
  | some e => ([], .error e)
  | none => publish sourceEstimate (loop rt r ((ks.zip bs).zip ws) 0 (0, 0))

def specification (rt : Runtime G H E) (r : Route) (ks bs : List (Input G)) (ws : List C) :
    Result G E (C × Rat) :=
  match refusal ks bs ws with
  | some e => ([], .error e)
  | none => publish (fun value => (value, 0)) (sumAt rt r ks bs ws 0)

theorem batch_result (rt : Runtime G H E) (r : Route)
    (ks bs : List (Input G)) (ws : List C) :
    publicBatch rt r ks bs ws = specification rt r ks bs ws := by
  unfold publicBatch specification
  rw [validated, loop_sum]
  cases refusal (E := E) ks bs ws with
  | some => rfl
  | none =>
    obtain ⟨seen, result⟩ := sumAt rt r ks bs ws 0
    cases result <;> simp [publish, Except.map, add, Rat.zero_add, sourceEstimate]

#print axioms single_result
#print axioms batch_result

-- Preserve the distinction between a binding error (no callback) and a
-- callback that returned a reached prefix with a typed evaluation failure.
theorem bound_result (rt : Runtime G H E) (r : Route)
    (left right : Owner (List C)) (kb bb : List P → Except E (List G))
    (kc bc : Owner (List C) → List G → Except E Unit)
    (ks bs : List (List P)) (ws : List C) :
    let ket := originalBind left kb kc
    let bra := originalBind right bb bc
    sourceBindCall (fun p => sourceStateBind kb kc p left)
        (fun p => sourceStateBind bb bc p right)
        (fun a b w => .ok (publicBatch rt r (a.map some) (b.map some) w)) ks bs ws =
      match ks.findSome? (failure ket), bs.findSome? (failure bra) with
      | some e, _ => .error e
      | none, some e => .error e
      | none, none => .ok (specification rt r
          ((ks.filterMap (output ket)).map some) ((bs.filterMap (output bra)).map some) ws) := by
  simp only [original_point, binding_failure_or_handoff, batch_result]
  rfl

-- Demand the same invocation, same operands, full return, exact sink and
-- first failure together in the ordinary checker.
example (rt : Runtime G H E) (r : Route) (i : Nat) (state : State G)
    (k b : Input G) (ks bs : List (Input G)) (ws : List C)
    (left right : Owner (List C)) (kb bb : List P → Except E (List G))
    (kc bc : Owner (List C) → List G → Except E Unit)
    (ps qs : List (List P)) :
    let ket := originalBind left kb kc
    let bra := originalBind right bb bc
    execute rt ⟨r, i, state⟩ = action rt ⟨r, i, state⟩ ∧
    (∀ owner xs, evaluate rt ⟨r, i, state⟩ = .ok (owner, xs) →
      owner = i ∧ xs.length = 2^state.width ∧
      ∃ v, action rt ⟨r, i, state⟩ = .ok v ∧ ∀ j : Fin (2^state.width), xs[j.val]? = some (v j)) ∧
    evaluate rt ⟨r, i, state⟩ = expected rt ⟨r, i, state⟩ ∧
    measured rt r i k b = pair (expected rt) (fun x y => reference (y.zip x)) r i k b ∧
    publicSingle rt r k b =
      (match reject [k] [b] with
       | some e => ([], .error e)
       | none => publish (fun v => (v, 0)) (ideal rt r 0 k b)) ∧
    publicBatch rt r ks bs ws = specification rt r ks bs ws ∧
    sourceBindCall (fun p => sourceStateBind kb kc p left)
        (fun p => sourceStateBind bb bc p right)
        (fun a b w => .ok (publicBatch rt r (a.map some) (b.map some) w)) ps qs ws =
      match ps.findSome? (failure ket), qs.findSome? (failure bra) with
      | some e, _ => .error e
      | none, some e => .error e
      | none, none => .ok (specification rt r
          ((ps.filterMap (output ket)).map some) ((qs.filterMap (output bra)).map some) ws) :=
  ⟨same_action rt _, full_output rt ⟨r, i, state⟩, same_evaluation rt _, by rw [measured_eq]; rfl,
   single_result rt r k b, batch_result rt r ks bs ws,
   bound_result rt r left right kb bb kc bc ps qs ws⟩

#print axioms bound_result
end ParametricOverlap
