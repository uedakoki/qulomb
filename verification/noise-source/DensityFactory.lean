import ActualDensityFactory
import TerminalPayload
import GpuDensityObservable
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace DensityFactory

open GpuDensityObservable (C)

abbrev Device := ActualDensityFactory.Device
abbrev InitialPlanes := ActualDensityFactory.InitialPlanes

-- No precision branch can borrow the opposite plane or a different owner.
-- Only the private Rust borrowing projection is interpreted here; the
-- original NumPy conversion, lifetime/ABI and device use remain boundaries.
theorem same_borrowed_planes (owned : InitialPlanes F32 F64) :
    ActualDensityFactory.borrowInitial owned = owned := by
  cases owned <;> rfl

inductive Precision where
  | f32 | f64

inductive Input (X : Type) where
  | circuit | circuitState | vector (value : X)

def initial : Input X → Option X
  | .circuit | .circuitState => none
  | .vector x => some x

inductive Mode where
  | estimate | standard | ideal

def wantsDiagonal : Mode → Bool
  | .estimate => ActualDensityFactory.estimateDiagonal
  | .standard | .ideal => ActualDensityFactory.sampleDiagonal

abbrev Terms T := List (Option T × C)
abbrev Placement A := Nat × List Nat × A

structure Request (Circuit X Payload T : Type) where
  circuit : Circuit
  device : Device
  precision : Precision
  input : Input X
  placements : List (Placement Payload)
  terms : Terms T
  limit : Option Nat
  mode : Mode

structure NativeRequest (Circuit State Channel T : Type) where
  circuit : Circuit
  precision : Precision
  state : State
  applications : List (Placement Channel)
  probabilities : Bool
  terms : List T
  limit : Option Nat

-- A Python owner can repeat, but the PyO3 table copies once per occurrence.
-- The recognized subscript, not a shape test, chooses which owned channel
-- gets borrowed at the accompanying original boundary.
def borrow (rows : List (Nat × A)) (owners : List K) : List (Option (Nat × K)) :=
  rows.zipIdx.map (fun (row, j) => owners[ActualDensityFactory.slot j]?.map (row.1, ·))

theorem borrow_original (rows : List (Nat × A)) (owners : List K) (index boundary : Nat)
    (payload : A) (owner : K) (atRow : rows[index]? = some (boundary, payload))
    (atOwner : owners[index]? = some owner) :
    (borrow rows owners)[index]? = some (some (boundary, owner)) := by
  simp [borrow, List.getElem?_zipIdx, atRow, atOwner, ActualDensityFactory.slot]

private theorem borrowedFold {A K : Type} (f : A → Except E K) (rows : List (Nat × A))
    (owners : List K) (encoded : rows.mapM (fun r => f r.2) = .ok owners) :
    ∃ result, (borrow rows owners).filterMap id = result ∧
      rows.mapM (fun r => (f r.2).map (r.1, ·)) = .ok result := by
  have recur : ∀ (ts : List (Nat × A)) (ks : List K),
      ts.mapM (fun r => f r.2) = .ok ks →
      ts.length = ks.length ∧
      ts.mapM (fun r => (f r.2).map (r.1, ·)) = .ok (ts.zipWith (fun r k => (r.1,k)) ks) := by
    intro ts
    induction ts with
    | nil =>
      intro ks h
      change Except.ok [] = Except.ok ks at h
      cases h
      exact ⟨rfl,rfl⟩
    | cons row rest ih =>
      intro ks h
      cases hd : f row.2 with
      | error e => simp [List.mapM_cons, hd, Bind.bind, Except.bind] at h
      | ok k =>
        cases tl : rest.mapM (fun r => f r.2) with
        | error e =>
          simp [List.mapM_cons, hd, tl, Bind.bind, Except.bind] at h
        | ok tail =>
          have next := ih tail tl
          simp [List.mapM_cons, hd, tl, Bind.bind, Except.bind,
            Pure.pure, Except.pure] at h
          subst ks
          exact ⟨by simpa using congrArg Nat.succ next.1,
            by rw [List.mapM_cons, next.2]
               simp [hd, Bind.bind, Except.bind, Except.map, Pure.pure, Except.pure]⟩
  have good := recur rows owners encoded
  let ordered := rows.zipWith (fun r k => (r.1,k)) owners
  have indexEq : borrow rows owners = ordered.map some := by
    apply List.ext_getElem?
    intro j
    simp only [ordered, borrow, List.getElem?_map, List.getElem?_zipIdx,
      Nat.zero_add, ActualDensityFactory.slot, List.getElem?_zipWith]
    cases a : rows[j]? with
    | none => rfl
    | some row =>
      have lt : j < owners.length := by
        rw [← good.1]
        by_contra h
        simp [List.getElem?_eq_none (Nat.le_of_not_gt h)] at a
      simp [List.getElem?_eq_getElem lt]
  exact ⟨ordered, by rw [indexEq, List.filterMap_map]; simp, good.2⟩

def native (r : Request Ckt X Payload T) (state : State) (rows : List (Placement K))
    (nativeLimit : Option Nat) : NativeRequest Ckt State K T :=
  ⟨r.circuit, r.precision, state, rows, wantsDiagonal r.mode,
    if wantsDiagonal r.mode then [] else GpuDensityObservable.askTerms r.terms, nativeLimit⟩

def choose (d : Device) (cpu metal cuda vulkan : A → Except E B) : A → Except E B :=
  ActualDensityFactory.chosen cpu metal cuda vulkan d

-- The density matrix itself is not returned to Python. The chosen executor
-- computes one outcome, then evaluates the requested native reductions on
-- that very committed matrix. The supplied finish is backend-specific:
-- this theorem does not impose common GPU/CPU floating-point guard order.
def nativeFrame (d : Device) (req : NativeRequest Ckt S K T)
    (cpu metal cuda vulkan : NativeRequest Ckt S K T → Except E Matrix)
    (finish : NativeRequest Ckt S K T → Matrix → Except E Frame) : Except E Frame :=
  (choose d cpu metal cuda vulkan req).bind (finish req)

structure Frame where
  probabilities : Option (List Rat)
  expectations : List Rat
  trace : Rat

inductive Public where
  | estimate (value : C) (error : Rat)
  | standard (rows : List (Nat × Nat))
  | ideal (rows : List (Nat × Rat))

def zero (mode : Mode) : Option Public :=
  match mode with
  | .estimate => none
  | .standard => some (.standard [])
  | .ideal => some (.ideal [])

def deliver (r : Request Ckt X Payload T) (shots : Nat) (p : Frame) (missing : E)
    (normalize : Ckt → Precision → List Rat → Except E (List Rat))
    (weighted : Terms T → Rat → List Rat → Except E C)
    (draw : List Rat → Nat → Except E (List Nat)) : Except E Public := do
  match r.mode with
  | .estimate =>
    let estimate ← weighted r.terms p.trace p.expectations
    return .estimate estimate 0
  | mode =>
    let some raw := p.probabilities | .error missing
    let ps ← normalize r.circuit r.precision raw
    match mode with
    | .ideal => return .ideal ((TerminalPayload.sparseRows 0 ps).map
        (fun row => (row.1, row.2*(shots : Rat))))
    | _ =>
      let counts ← draw ps shots
      return .standard (TerminalPayload.sparseRows 0 counts)

-- The actual adapter preserves the boundary and ordered targets while
-- obtaining matrices from the validated plan's payload owners. The numeric
-- materializer and existing cache/owner accounting are separate leaves.
def materialized (rows : List (Placement P)) (lookup : P → M) : List (Placement M) :=
  rows.map (fun (boundary,targets,value) => (boundary,targets,lookup value))

theorem materialized_original (rows : List (Placement P)) (lookup : P → M)
    (i boundary : Nat) (targets : List Nat) (value : P) (atI : rows[i]? = some (boundary,targets,value)) :
    (materialized rows lookup)[i]? = some (boundary,targets,lookup value) := by
  simp [materialized, atI]

-- Parameterized numerical/FFI leaves, not shared backend policy. In
-- particular, borrowed preflight has no native budget/owner output.
structure Leaves (Ckt X Payload Material S K T E N Matrix : Type) where
  quota : Request Ckt X Payload T → Except E Unit
  materialize : Request Ckt X Payload T → Except E (Payload → Material)
  -- Python's initial conversion, then the native value/capability/budget
  -- checks and preparation (including the accepted native limit).
  prepare : Request Ckt X Payload T → Option X → List (Placement Material) →
    Except E (S × Option Nat)
  copy : Material → Except E K
  validate : NativeRequest Ckt S K T → Except E Unit
  cpu : NativeRequest Ckt S K T → Except N Matrix
  metal : NativeRequest Ckt S K T → Except N Matrix
  vulkan : NativeRequest Ckt S K T → Except N Matrix
  cuda : NativeRequest Ckt S K T → Except N Matrix
  finish : NativeRequest Ckt S K T → Matrix → Except N Frame
  publicError : N → E
  missing : E
  normalize : Ckt → Precision → List Rat → Except E (List Rat)
  weighted : Terms T → Rat → List Rat → Except E C
  draw : List Rat → Nat → Except E (List Nat)

def prepareFrame (r : Request Ckt X Payload T)
    (calls : Leaves Ckt X Payload M (InitialPlanes F32 F64) K T E N Matrix) : Except E Frame := do
  calls.quota r
  let lookup ← calls.materialize r
  let rows := materialized r.placements lookup
  let (represented, nativeLimit) ← calls.prepare r (initial r.input) rows
  let owners ← rows.mapM (fun row => (calls.copy row.2.2).map (row.2.1, ·))
  let state := ActualDensityFactory.borrowInitial represented
  let req := native r state ((borrow rows owners).filterMap id) nativeLimit
  calls.validate req
  (nativeFrame r.device req calls.cpu calls.metal calls.cuda calls.vulkan calls.finish).mapError calls.publicError

def run (r : Request Ckt X Payload T) (shots : Nat)
    (calls : Leaves Ckt X Payload M (InitialPlanes F32 F64) K T E N Matrix) : Except E Public := do
  if shots = 0 then
    if let some rows := zero r.mode then return rows
  let frame ← prepareFrame r calls
  deliver r shots frame calls.missing calls.normalize calls.weighted calls.draw

theorem no_sample_after_failed_probability (r : Request Ckt X P T) (shots : Nat) (raw : Frame)
    (d : List Rat) (bad missing : E) (norm : Ckt → Precision → List Rat → Except E (List Rat))
    (weigh : Terms T → Rat → List Rat → Except E C)
    (draw : List Rat → Nat → Except E (List Nat))
    (got : raw.probabilities = some d) (failure : norm r.circuit r.precision d = .error bad)
    (mode : r.mode = .standard ∨ r.mode = .ideal) :
    deliver r shots raw missing norm weigh draw = .error bad := by
  rcases mode with mode | mode <;>
    simp [deliver, mode, got, failure, Bind.bind, Except.bind]

theorem missing_diagonal_stops (r : Request Ckt X P T) (shots : Nat) (raw : Frame)
    (missing : E) (norm : Ckt → Precision → List Rat → Except E (List Rat))
    (weigh : Terms T → Rat → List Rat → Except E C)
    (draw : List Rat → Nat → Except E (List Nat))
    (omitted : raw.probabilities = none) (mode : r.mode = .standard ∨ r.mode = .ideal) :
    deliver r shots raw missing norm weigh draw = .error missing := by
  rcases mode with mode | mode <;> simp [deliver, mode, omitted]

theorem chosen_public_consumers (r : Request Ckt X P T) (shots : Nat) (raw : Frame)
    (d ps : List Rat) (counts : List Nat) (x : C) (missing : E)
    (norm : Ckt → Precision → List Rat → Except E (List Rat))
    (weigh : Terms T → Rat → List Rat → Except E C)
    (draw : List Rat → Nat → Except E (List Nat)) :
    (r.mode = .estimate → weigh r.terms raw.trace raw.expectations = .ok x →
      deliver r shots raw missing norm weigh draw = .ok (.estimate x 0)) ∧
    (r.mode = .ideal → raw.probabilities = some d → norm r.circuit r.precision d = .ok ps →
      deliver r shots raw missing norm weigh draw =
      .ok (.ideal ((TerminalPayload.sparseRows 0 ps).map (fun row => (row.1,row.2*(shots : Rat)))))) ∧
    (r.mode = .standard → raw.probabilities = some d → norm r.circuit r.precision d = .ok ps →
      draw ps shots = .ok counts → deliver r shots raw missing norm weigh draw =
      .ok (.standard (TerminalPayload.sparseRows 0 counts))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro mode weighted
    simp [deliver, mode, Bind.bind, Except.bind, Pure.pure, Except.pure, weighted]
  · intro mode diag normalized
    simp [deliver, mode, diag, Bind.bind, Except.bind, Pure.pure, Except.pure, normalized]
  · intro mode diag normalized sampled
    simp [deliver, mode, diag, Bind.bind, Except.bind, Pure.pure, Except.pure, normalized, sampled]

theorem exact_weighted_readback (trace : Rat) (observe : T → Rat) (ts : Terms T) :
    GpuDensityObservable.combine trace (0,0) ts ((GpuDensityObservable.askTerms ts).map observe) =
      some (ts.foldl (fun acc (word, coeff) =>
        GpuDensityObservable.addC acc (GpuDensityObservable.scale coeff (word.elim trace observe))) (0,0)) :=
  GpuDensityObservable.ordered_combine trace observe ts (0,0)

-- Three backends need not implement identical finite arithmetic or native
-- diagnostic ordering. Their selected, once-only execution produces one
-- matrix or a reachable error; that exact outcome controls publication.
theorem same_call (r : Request Ckt X P T) (shots : Nat)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix) (represented : InitialPlanes F32 F64) (lookup : P → M)
    (owners : List (List Nat × K)) (plan : List (Placement K)) (limit : Option Nat)
    (reached : 0 < shots ∨ r.mode = .estimate)
    (within : hooks.quota r = .ok ()) (material : hooks.materialize r = .ok lookup)
    (input : hooks.prepare r (initial r.input) (materialized r.placements lookup) =
      .ok (represented, limit))
    (copies : (materialized r.placements lookup).mapM (fun row =>
      (hooks.copy row.2.2).map (row.2.1, ·)) = .ok owners)
    (ordered : (materialized r.placements lookup).mapM (fun (boundary,targets,value) =>
      (hooks.copy value).map (boundary,targets, ·)) = .ok plan)
    (valid : hooks.validate (native r represented plan limit) = .ok ()) :
    let prepared : NativeRequest Ckt (InitialPlanes F32 F64) K T :=
      ⟨r.circuit, r.precision, represented, plan,
        (match r.mode with | .estimate => false | _ => true),
        (match r.mode with | .estimate => GpuDensityObservable.askTerms r.terms | _ => []), limit⟩
    let running :=
      match r.device with
      | .cpu => hooks.cpu prepared
      | .metal => hooks.metal prepared
      | .cuda => hooks.cuda prepared
      | .vulkan => hooks.vulkan prepared
    run r shots hooks =
      match running.bind (hooks.finish prepared) with
      | .error reason => Except.error (hooks.publicError reason)
      | .ok result => deliver r shots result hooks.missing hooks.normalize hooks.weighted hooks.draw := by
  let rows := materialized r.placements lookup
  have lineage : rows.mapM (fun row =>
      ((hooks.copy row.2.2).map (row.2.1, ·)).map (row.1, ·)) = .ok plan := by
    change List.mapM _ rows = Except.ok plan
    convert ordered using 2
    funext row
    obtain ⟨boundary,targets,value⟩ := row
    cases h : hooks.copy value <;> simp [h, Except.map]
  obtain ⟨other, same, enc⟩ := borrowedFold
    (fun pair : List Nat × M => (hooks.copy pair.2).map (pair.1, ·)) rows owners copies
  have pair : other = plan := Except.ok.inj (enc.symm.trans lineage)
  have borrowed : (borrow (materialized r.placements lookup) owners).filterMap (fun x => x) = plan :=
    same.trans pair
  have arm (d : Device) (q : NativeRequest Ckt (InitialPlanes F32 F64) K T) :
      (match d with | .cpu => hooks.cpu q | .metal => hooks.metal q | .cuda => hooks.cuda q
                    | .vulkan => hooks.vulkan q) =
        choose d hooks.cpu hooks.metal hooks.cuda hooks.vulkan q := by cases d <;> rfl
  dsimp only
  rw [arm]
  have request : (⟨r.circuit, r.precision, represented, plan,
        (match r.mode with | .estimate => false | _ => true),
        (match r.mode with | .estimate => GpuDensityObservable.askTerms r.terms | _ => []), limit⟩ :
          NativeRequest Ckt (InitialPlanes F32 F64) K T) = native r represented plan limit := by
    cases h : r.mode <;>
      simp [native, wantsDiagonal, h, ActualDensityFactory.estimateDiagonal, ActualDensityFactory.sampleDiagonal]
  rw [request]
  change _ = match nativeFrame r.device (native r represented plan limit)
    hooks.cpu hooks.metal hooks.cuda hooks.vulkan hooks.finish with
    | .error reason => Except.error (hooks.publicError reason)
    | .ok frame => deliver r shots frame hooks.missing hooks.normalize hooks.weighted hooks.draw
  have tail (result : Except N Frame) :
      (result.mapError hooks.publicError).bind (fun frame =>
        deliver r shots frame hooks.missing hooks.normalize hooks.weighted hooks.draw) =
      (match result with
       | .error reason => Except.error (hooks.publicError reason)
       | .ok frame => deliver r shots frame hooks.missing hooks.normalize hooks.weighted hooks.draw) := by
    cases result <;> rfl
  specialize tail (nativeFrame r.device (native r represented plan limit)
    hooks.cpu hooks.metal hooks.cuda hooks.vulkan hooks.finish)
  rcases reached with positive | estimate
  · simpa [run, prepareFrame, Nat.ne_of_gt positive, within, material, input, copies, borrowed, valid, same_borrowed_planes,
      Bind.bind, Except.bind] using tail
  · by_cases h : shots = 0
    · simpa [run, prepareFrame, h, estimate, zero, within, material, input, copies, borrowed, valid, same_borrowed_planes,
        Bind.bind, Except.bind] using tail
    · simpa [run, prepareFrame, h, within, material, input, copies, borrowed, valid, same_borrowed_planes, Bind.bind, Except.bind] using tail

private theorem preparation_failed (r : Request Ckt X P T) (shots : Nat)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix)
    (reached : 0 < shots ∨ r.mode = .estimate) {err : E}
    (fail : prepareFrame r hooks = .error err) : run r shots hooks = .error err := by
  by_cases h : shots = 0
  · have mode := reached.resolve_left (by omega)
    simp [run, h, mode, zero, fail, Bind.bind, Except.bind]
  · simp [run, h, fail, Bind.bind, Except.bind]

theorem first_preparation_failure (r : Request Ckt X P T) (shots : Nat) (error : E)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix) (reached : 0 < shots ∨ r.mode = .estimate) :
    (hooks.quota r = .error error → run r shots hooks = .error error) ∧
    (hooks.quota r = .ok () → hooks.materialize r = .error error → run r shots hooks = .error error) ∧
    (∀ lookup, hooks.quota r = .ok () → hooks.materialize r = .ok lookup →
      hooks.prepare r (initial r.input) (materialized r.placements lookup) = .error error →
      run r shots hooks = .error error) ∧
    (∀ lookup prepared, hooks.quota r = .ok () → hooks.materialize r = .ok lookup →
      hooks.prepare r (initial r.input) (materialized r.placements lookup) = .ok prepared →
      (materialized r.placements lookup).mapM (fun row =>
        (hooks.copy row.2.2).map (row.2.1, ·)) = .error error → run r shots hooks = .error error) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro fail
    apply preparation_failed r shots hooks reached
    simp [prepareFrame, fail, Bind.bind, Except.bind]
  · intro good fail
    apply preparation_failed r shots hooks reached
    simp [prepareFrame, good, fail, Bind.bind, Except.bind]
  · intro lookup good ready fail
    apply preparation_failed r shots hooks reached
    simp [prepareFrame, good, ready, fail, Bind.bind, Except.bind]
  · intro lookup prepared good ready state fail
    apply preparation_failed r shots hooks reached
    simp [prepareFrame, good, ready, state, fail, Bind.bind, Except.bind]

theorem rejected_native_request (r : Request Ckt X P T) (shots : Nat)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix) (reached : 0 < shots ∨ r.mode = .estimate) (error : E)
    (lookup : P → M) (represented : InitialPlanes F32 F64) (limit : Option Nat) (owners : List (List Nat × K))
    (within : hooks.quota r = .ok ()) (material : hooks.materialize r = .ok lookup)
    (input : hooks.prepare r (initial r.input) (materialized r.placements lookup) =
      .ok (represented, limit))
    (copies : (materialized r.placements lookup).mapM (fun row =>
      (hooks.copy row.2.2).map (row.2.1, ·)) = .ok owners)
    (failure : hooks.validate
      (native r represented ((borrow (materialized r.placements lookup) owners).filterMap id) limit) =
        .error error) :
    run r shots hooks = .error error := by
  have fail : hooks.validate (native r represented
      ((borrow (materialized r.placements lookup) owners).filterMap (fun x => x)) limit) =
      .error error := failure
  apply preparation_failed r shots hooks reached
  simp [prepareFrame, within, material, input, copies, fail, same_borrowed_planes, Bind.bind, Except.bind]

def samplerEntry (mode : Mode) (shotCount : Except E Nat) (request : Except E R)
    (call : R → Nat → Except E Public) : Except E Public := do
  let shots ← shotCount
  if shots = 0 then
    if let some rows := zero mode then return rows
  let r ← request
  call r shots

theorem zero_before_request (request : Except E R) (call : R → Nat → Except E Public) :
    samplerEntry .standard (.ok 0) request call = .ok (.standard []) ∧
    samplerEntry .ideal (.ok 0) request call = .ok (.ideal []) := ⟨rfl,rfl⟩

theorem sampler_reached_error (mode : Mode) (call : R → Nat → Except E Public)
    (request : Except E R) (n : Nat) (error : E) (positive : 0 < n) :
    samplerEntry mode (.error error) request call = .error error ∧
    samplerEntry mode (.ok n) (.error error) call = .error error := by
  exact ⟨rfl, by simp [samplerEntry, Nat.ne_of_gt positive, Bind.bind, Except.bind]⟩

-- A finite distinguishability check, not a native/driver execution.
example :
    (((borrow [(0,()),(0,())] [0,1]).filterMap id).foldl
      (fun basis (_, q) => basis ^^^ (1 <<< q)) (0 : Nat)) = 3 := by decide

theorem actual_modes : ActualDensityFactory.samplerModes =
    [(false, false), (false, true), (true, false), (true, true)] := rfl

example (x : X) : initial (.circuit : Input X) = none ∧
    initial (.circuitState : Input X) = none ∧ initial (.vector x) = some x :=
  ⟨rfl,rfl,rfl⟩

-- The ordinary run consumes arbitrary-source endpoints, not just their names.
example (r : Request Ckt X P T) (shots : Nat)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix) (represented : InitialPlanes F32 F64) (lookup : P → M)
    (owners : List (List Nat × K)) (plan : List (Placement K)) (limit : Option Nat)
    (reached : 0 < shots ∨ r.mode = .estimate)
    (within : hooks.quota r = .ok ()) (material : hooks.materialize r = .ok lookup)
    (input : hooks.prepare r (initial r.input) (materialized r.placements lookup) =
      .ok (represented, limit))
    (copies : (materialized r.placements lookup).mapM (fun row =>
      (hooks.copy row.2.2).map (row.2.1, ·)) = .ok owners)
    (ordered : (materialized r.placements lookup).mapM (fun (boundary,targets,value) =>
      (hooks.copy value).map (boundary,targets, ·)) = .ok plan)
    (valid : hooks.validate (native r represented plan limit) = .ok ()) :
    let prepared : NativeRequest Ckt (InitialPlanes F32 F64) K T :=
      ⟨r.circuit, r.precision, represented, plan,
        (match r.mode with | .estimate => false | _ => true),
        (match r.mode with | .estimate => GpuDensityObservable.askTerms r.terms | _ => []), limit⟩
    let running :=
      match r.device with
      | .cpu => hooks.cpu prepared
      | .metal => hooks.metal prepared
      | .cuda => hooks.cuda prepared
      | .vulkan => hooks.vulkan prepared
    run r shots hooks =
      match running.bind (hooks.finish prepared) with
      | .error reason => Except.error (hooks.publicError reason)
      | .ok result => deliver r shots result hooks.missing hooks.normalize hooks.weighted hooks.draw :=
  same_call r shots hooks represented lookup owners plan limit reached within material input copies ordered valid

example (rows : List (Nat × A)) (owners : List K) (index boundary : Nat)
    (payload : A) (owner : K) (here : rows[index]? = some (boundary,payload))
    (copied : owners[index]? = some owner) :
    (borrow rows owners)[index]? = some (some (boundary, owner)) :=
  borrow_original rows owners index boundary payload owner here copied

-- Independent demand on the live source-projected borrow and absent payload,
-- including both samplers with arbitrary possible normalization / draw.
example (re im : List F32) :
    ActualDensityFactory.borrowInitial (.f32 re im : InitialPlanes F32 F64) =
      .f32 re im := same_borrowed_planes _
example (re im : List F64) :
    ActualDensityFactory.borrowInitial (.f64 re im : InitialPlanes F32 F64) =
      .f64 re im := same_borrowed_planes _

example (r : Request Ckt X P T) (shots : Nat) (raw : Frame) (missing : E)
    (norm : Ckt → Precision → List Rat → Except E (List Rat))
    (weigh : Terms T → Rat → List Rat → Except E C) (draw : List Rat → Nat → Except E (List Nat))
    (absent : raw.probabilities = none) :
    (r.mode = .standard → deliver r shots raw missing norm weigh draw = .error missing) ∧
    (r.mode = .ideal → deliver r shots raw missing norm weigh draw = .error missing) :=
  ⟨fun mode => missing_diagonal_stops r shots raw missing norm weigh draw absent (.inl mode),
    fun mode => missing_diagonal_stops r shots raw missing norm weigh draw absent (.inr mode)⟩

-- The factory already owns a generator. NumPy supplies the full transition
-- of that owner, even on a draw error. No assumptions about its internal
-- stream, rollback, or whether a particular result advances bit state.
abbrev HostDraw (R E : Type) :=
  R → List Rat → Nat → R × Except E (List Nat)

def readyToDraw (shots : Except E Nat) (withinHost : Nat → Except E Unit)
    (prepare : Unit → Except E (List Rat)) : Except E (Option (List Rat × Nat)) := do
  let n ← shots
  if n = 0 then return none
  withinHost n
  let probs ← prepare ()
  return some (probs, n)

def densityReady (r : Request Ckt X Payload T)
    (calls : Leaves Ckt X Payload M (InitialPlanes F32 F64) K T E N Matrix)
    (withinHost : Nat → Except E Unit) (shots : Except E Nat) :
    Except E (Option (List Rat × Nat)) :=
  readyToDraw (ActualDensityFactory.sourceShotValidation shots) withinHost fun _ => do
    let frame ← prepareFrame r calls
    let some ps := frame.probabilities | .error calls.missing
    calls.normalize r.circuit r.precision ps

def retainedCall (fresh : R) (draw : HostDraw R E) (r : R)
    (ready : Except E (Option (List Rat × Nat))) : R × Nat × Except E Public :=
  match ready with
  | .error why => (r, 0, .error why)
  | .ok none => (r, 0, .ok (.standard []))
  | .ok (some (ps, n)) =>
    let (next, result) := draw (if ActualDensityFactory.sourceRetainsRng then r else fresh) ps n
    (if ActualDensityFactory.sourceRetainsRng then next else r,
      ActualDensityFactory.sourceHostCalls, result.map (fun cs => .standard (TerminalPayload.sparseRows 0 cs)))

theorem draw_return_is_retained (fresh r next : R) (draw : HostDraw R E)
    (ps : List Rat) (shots : Nat) (out : Except E (List Nat))
    (result : draw r ps shots = (next, out)) :
    retainedCall fresh draw r (.ok (some (ps, shots))) =
      (next, 1, out.map (fun cs => .standard (TerminalPayload.sparseRows 0 cs))) := by
  have keep : ActualDensityFactory.sourceRetainsRng = true := rfl
  simp [retainedCall, keep, result, ActualDensityFactory.sourceHostCalls]

theorem skipped_preserves_rng (fresh r : R) (draw : HostDraw R E)
    (withinHost : Nat → Except E Unit) (prepare : Unit → Except E (List Rat)) (error : E) (n : Nat) :
    retainedCall fresh draw r (readyToDraw (.ok 0) withinHost prepare) =
      (r, 0, .ok (.standard [])) ∧
    retainedCall fresh draw r (readyToDraw (.error error) withinHost prepare) =
      (r, 0, .error error) ∧
    (0 < n → withinHost n = .error error →
      retainedCall fresh draw r (readyToDraw (.ok n) withinHost prepare) = (r, 0, .error error)) ∧
    (0 < n → withinHost n = .ok () → prepare () = .error error →
      retainedCall fresh draw r (readyToDraw (.ok n) withinHost prepare) = (r, 0, .error error)) := by
  refine ⟨rfl, rfl, ?_, ?_⟩
  · intro positive bad
    simp [readyToDraw, retainedCall, Nat.ne_of_gt positive, bad, Bind.bind, Except.bind]
  · intro positive within bad
    simp [readyToDraw, retainedCall, Nat.ne_of_gt positive, within, bad, Bind.bind, Except.bind]

theorem observed_density_ready (r : Request Ckt X P T)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix)
    (cap : Nat → Except E Unit) (n : Nat) (frame : Frame) (raw probs : List Rat)
    (positive : 0 < n) (allowed : cap n = .ok ())
    (formed : prepareFrame r hooks = .ok frame) (diagonal : frame.probabilities = some raw)
    (valid : hooks.normalize r.circuit r.precision raw = .ok probs) :
    densityReady r hooks cap (.ok n) = .ok (some (probs, n)) := by
  simp [densityReady, ActualDensityFactory.sourceShotValidation, readyToDraw,
    Nat.ne_of_gt positive, allowed, formed, diagonal, valid, Bind.bind,
    Except.bind, Pure.pure, Except.pure]

theorem density_validation_keeps_rng (r : Request Ckt X P T)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix) (cap : Nat → Except E Unit)
    (fresh state : R) (draw : HostDraw R E) (n : Nat) (frame : Frame) (raw : List Rat) (err : E)
    (positive : 0 < n) (allowed : cap n = .ok ())
    (formed : prepareFrame r hooks = .ok frame) (diagonal : frame.probabilities = some raw)
    (invalid : hooks.normalize r.circuit r.precision raw = .error err) :
    retainedCall fresh draw state (densityReady r hooks cap (.ok n)) = (state, 0, .error err) := by
  simp [densityReady, ActualDensityFactory.sourceShotValidation, readyToDraw, retainedCall,
    Nat.ne_of_gt positive, allowed, formed, diagonal,
    invalid, Bind.bind, Except.bind]

-- The normal typed endpoint feeds the second real density result to the
-- state after A, not to the construction seed nor to a throwaway receiver.
example (ra bad rb : Request Ckt X P T)
    (hooks : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N Matrix) (cap : Nat → Except E Unit)
    (fresh initial afterA afterB : R) (draw : HostDraw R E)
    (n badN m : Nat) (a badFrame b : Frame) (rawA rawBad rawB ps qs : List Rat)
    (first second : List Nat) (invalidShots err : E) (n0 : 0 < n) (bad0 : 0 < badN) (m0 : 0 < m)
    (capA : cap n = .ok ()) (capBad : cap badN = .ok ()) (capB : cap m = .ok ())
    (frameA : prepareFrame ra hooks = .ok a) (frameBad : prepareFrame bad hooks = .ok badFrame)
    (frameB : prepareFrame rb hooks = .ok b)
    (diagA : a.probabilities = some rawA) (diagBad : badFrame.probabilities = some rawBad)
    (diagB : b.probabilities = some rawB)
    (validA : hooks.normalize ra.circuit ra.precision rawA = .ok ps)
    (invalid : hooks.normalize bad.circuit bad.precision rawBad = .error err)
    (validB : hooks.normalize rb.circuit rb.precision rawB = .ok qs)
    (aDraw : draw initial ps n = (afterA, .ok first))
    (bDraw : draw afterA qs m = (afterB, .ok second)) :
    let aCall := retainedCall fresh draw initial (densityReady ra hooks cap (.ok n))
    let empty := retainedCall fresh draw aCall.1 (densityReady bad hooks cap (.ok 0))
    let badCount := retainedCall fresh draw empty.1 (densityReady bad hooks cap (.error invalidShots))
    let refused := retainedCall fresh draw badCount.1 (densityReady bad hooks cap (.ok badN))
    let bCall := retainedCall fresh draw refused.1 (densityReady rb hooks cap (.ok m))
    aCall = (afterA, 1, .ok (.standard (TerminalPayload.sparseRows 0 first))) ∧
      empty = (afterA, 0, .ok (.standard [])) ∧
      badCount = (afterA, 0, .error invalidShots) ∧ refused = (afterA, 0, .error err) ∧
      bCall = (afterB, 1, .ok (.standard (TerminalPayload.sparseRows 0 second))) := by
  dsimp only
  rw [observed_density_ready _ _ _ _ _ _ _ n0 capA frameA diagA validA,
    draw_return_is_retained _ _ _ _ _ _ _ aDraw]
  rw [show retainedCall fresh draw afterA (densityReady bad hooks cap (.ok 0)) =
    (afterA, 0, .ok (.standard [])) from rfl]
  rw [show retainedCall fresh draw afterA (densityReady bad hooks cap (.error invalidShots)) =
    (afterA, 0, .error invalidShots) from rfl]
  rw [density_validation_keeps_rng _ _ _ _ _ _ _ _ _ _ bad0 capBad frameBad diagBad invalid]
  rw [observed_density_ready _ _ _ _ _ _ _ m0 capB frameB diagB validB,
    draw_return_is_retained _ _ _ _ _ _ _ bDraw]
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``same_borrowed_planes, ``missing_diagonal_stops, ``borrow_original, ``materialized_original, ``no_sample_after_failed_probability,
      ``chosen_public_consumers, ``exact_weighted_readback, ``same_call, ``first_preparation_failure,
      ``rejected_native_request, ``zero_before_request, ``sampler_reached_error, ``actual_modes, ``draw_return_is_retained,
      ``skipped_preserves_rng,
      ``observed_density_ready, ``density_validation_keeps_rng] do
    let forbidden := (← Lean.collectAxioms name).filter (fun axiomName => !allowed.contains axiomName)
    if !forbidden.isEmpty then
      Lean.throwError m!"{name}: unexpected axioms {forbidden.toList}"

end DensityFactory
