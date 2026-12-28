import MetalEntry

namespace MetalEntry
open MetalAction MetalInterval MetalOrigin FusedMetal FusedMetal.Wide

-- Symbolic buffer roles name creation sites, not hypothetical raw handles.
inductive Bank where | state | fused | unitary deriving DecidableEq
abbrev Handle := Bank × Bool

def owners : Owners Handle :=
  (⟨(.state,false),(.fused,false),(.unitary,false)⟩,
   ⟨(.state,true),(.fused,true),(.unitary,true)⟩)

abbrev Work := Job Gate Atom
def schedule (p : Plan) := jobs view target (blocks p.gates p.fused)
def count : Work → Nat
  | .diagonal gs => gs.length
  | _ => 0

def diagonalSize (p : Plan) := ((schedule p).map count).sum
def hasFused (p : Plan) := (schedule p).any fun j => j.stage == .fused
def arity : Work → Nat
  | .unitary (.unitary qs _) => qs.length
  | _ => 0

def largest (p : Plan) := ((schedule p).map arity).foldl max 0
def matrixBytes (k : Nat) := (2^k)*(2^k)*4

inductive Member where
  | plane (h : Handle)
  | matrix (imag : Bool)
  | targets (high : Bool)
  | descriptors
  | phase (imag : Bool)
  deriving DecidableEq

def planes (b : Bank) : List Member := [.plane (b,false),.plane (b,true)]
def members (p : Plan) : List Member :=
  planes .state ++ (if hasFused p then planes .fused else []) ++
  (if largest p = 0 then [] else planes .unitary ++
    [.matrix false,.matrix true,.targets false,.targets true]) ++
  (if diagonalSize p = 0 then [] else [.descriptors,.phase false,.phase true])

def bytes (p : Plan) : Member → Nat
  | .plane _ => p.len * 4
  | .matrix _ => matrixBytes (largest p)
  | .targets _ => largest p * 4
  | .descriptors => diagonalSize p * 7 * 4
  | .phase _ => diagonalSize p * 4 * 4

inductive Fault where
  | unavailable
  | unsupportedWidth
  | overflow (operation : String)
  | limit (requested cap : Nat)
  | allocation (requested : Nat)
  | backend (detail : String)
  deriving DecidableEq

structure Limits where
  alignment : Nat
  cap : Nat
  plane : Nat
  maxUnits : Nat
  maxBlock : Nat × Nat × Nat
  block : Nat → Nat × Nat × Nat
  mx : Nat
  my : Nat
  mz : Nat
  supports : Bool → Bool

def align (n a : Nat) := if a ≤ 1 ∨ n % a = 0 then n else n + (a - n % a)

def page (d : Limits) (n : Nat) : Except Fault Unit :=
  let u := align n d.alignment
  if d.alignment = 0 then .error (.backend "metal reported zero allocation alignment")
  else if 2^64 ≤ u then .error (.overflow "allocation alignment rounding")
  else if u > d.cap then .error (.limit u d.cap) else .ok ()

theorem launch_known (r : Req) : launchError (launcher r) ≠ "" := by
  cases r with
  | single a =>
    cases a with
    | toggle cs q h _ => rcases cs with _ | ⟨_, _ | _⟩ <;> simp [launcher,launchError]
    | _ => simp [launcher,launchError]
  | _ => simp [launcher,launchError]

theorem page_iff (d : Limits) (n : Nat) :
    page d n = .ok () ↔ d.alignment ≠ 0 ∧ align n d.alignment < 2^64 ∧
      align n d.alignment ≤ d.cap := by
  unfold page
  dsimp
  grind

structure Transfer where
  byteCount : Nat
  address : Nat
  decoded : Option (List Rat)

-- Index every issued launch. An identical later launch can fail even if
-- the first succeeded. Only generic unitaries consume conversion flags.
structure Frame where
  ordinal : Nat
  cursor : Nat
  conversions : List Bool
  exact : State

inductive Data where
  | empty
  | scalars (xs : List Rat)
  | words (xs : List (BitVec 32))

def fields (s : Slot) : List (BitVec 32) :=
  [BitVec.ofNat 32 s.kind,s.a,s.b,s.c,s.d,s.p,s.q]

def slots : Work → List Slot
  | .diagonal gs => gs.map slot
  | _ => []

def upload (p : Plan) (x : State) : Member → Data
  | .plane (.state,im) => .scalars ((List.range p.len).map fun i =>
      if im then (x i).2 else (x i).1)
  | .descriptors => .words (((schedule p).flatMap slots).flatMap fields)
  | .phase im => .scalars (((schedule p).flatMap slots).flatMap fun d =>
      (List.range 4).map fun k => if im then (d.phase k).2 else (d.phase k).1)
  | _ => .empty

theorem table_length (js : List Work) : (js.flatMap slots).length = (js.map count).sum := by
  induction js with
  | nil => rfl
  | cons j js ih => cases j <;> simp [slots,count,ih]

theorem table_slice (before after : List Work) (gs : List Gate) :
    let table := (before ++ Job.diagonal gs :: after).flatMap slots
    (table.drop (before.map count).sum).take gs.length = gs.map slot := by
  simp only [List.flatMap_append,List.flatMap_cons,slots,← table_length]
  rw [List.drop_left]
  simp

-- Responses only at external operations. The same ordinal can be used by
-- several uploads, distinguished by the member being initialized.
structure Runtime where
  limits : Limits
  clientReady : Bool
  reserve : Nat → Member → Nat → Bool
  create : Nat → Member → Nat → Data → Bool
  launch : Nat → Nat → Attempt Handle → Shape → Bool
  sync : Handle × Handle → Bool
  readOne : Handle → Option Transfer

def width (len : Nat) (lanes : List Nat) : Bool :=
  decide (len > 2^32-1) || lanes.any fun x => decide (x / 2^32 % 2^32 ≠ 0)

theorem width_spec (len : Nat) (xs : List Nat) (valid : ∀ i ∈ xs, i < 2^64) :
    width len xs = false ↔ len < 2^32 ∧ ∀ i ∈ xs, i < 2^32 := by
  simp only [width,Bool.or_eq_false_iff,decide_eq_false_iff_not,List.any_eq_false,
    decide_eq_true_eq,ne_eq,Classical.not_not]
  constructor
  · rintro ⟨h,lanes⟩
    exact ⟨by omega,fun i hi => by have := lanes i hi; have := valid i hi; omega⟩
  · rintro ⟨h,lanes⟩
    exact ⟨by omega,fun i hi => by have := lanes i hi; omega⟩

def operand (p : Plan) (start : Nat) : Req → Nat × List Nat
  | .matrix (q,_) | .single (.pair (q,_)) => (p.len,[2^q])
  | .fused gs => (p.len,gs.map Prod.fst)
  | .diagonal ds =>
    let last := start + (ds.length - 1)
    (max (max p.len (7*diagonalSize p)) (4*diagonalSize p),
      [start,ds.length,ds.length-1,last,last*7+6,last*4+3])
  | .single (.control cs q _ _) => (p.len,[(mask cs).toNat,q])
  | .single (.toggle cs q _ _) => (p.len,cs ++ [q])
  | .single (.cz a b) | .single (.swap a b _) | .single (.two a b _ _) => (p.len,[a,b])
  | .single (.rotation sites _ _) => (p.len,sites.map Prod.fst)
  | .unitary (.unitary qs _) => (max p.len (2^qs.length * 2^qs.length),qs)
  | _ => (p.len,[])

def reserve (rt : Runtime) (k : Nat) (m : Member) (n : Nat) : Except Fault Unit :=
  if rt.reserve k m n then .ok () else .error (.allocation n)

def create (rt : Runtime) (k : Nat) (m : Member) (n : Nat) (data : Data) : Except Fault Unit :=
  if rt.create k m n data then .ok () else
    .error (.backend (match m with
      | .plane (.fused,_) | .plane (.unitary,_) => "metal empty buffer creation failed"
      | _ => "metal buffer creation failed"))

def prepare (rt : Runtime) (p : Plan) (k start : Nat) (convert : Bool) (a : Attempt Handle) : Except Fault Grid := do
  let d := rt.limits
  match a.op with
  | .unitary (.unitary qs values) =>
    let n := qs.length
    let mat := matrixBytes n
    if convert then
      reserve rt k (.matrix false) mat
      reserve rt k (.matrix true) mat
    reserve rt k (.targets false) (4*n)
    reserve rt k (.targets true) (4*n)
    reserve rt k .descriptors (8*n)
    page d mat
    page d (4*n)
    let indices := List.range ((2^n)*(2^n))
    create rt k (.matrix false) mat (.scalars (indices.map fun i => (values i).1))
    create rt k (.matrix true) mat (.scalars (indices.map fun i => (values i).2))
    create rt k (.targets false) (4*n) (.words (qs.map fun q => low (1 <<< q)))
    create rt k (.targets true) (4*n) (.words (qs.map fun q => high (1 <<< q)))
  | .single (.rotation sites _ _) => reserve rt k .descriptors (8*sites.length)
  | _ => pure ()
  let (len,lanes) := operand p start a.op
  let wide := width len lanes
  if !d.supports wide then throw .unsupportedWidth
  if d.plane = 0 ∨ d.plane > d.maxUnits then throw (.backend "invalid gate plane size")
  let (x,y,z) := d.block (NativeRawGrid.work (task a.op) a.len)
  if x > d.maxBlock.1 ∨ y > d.maxBlock.2.1 ∨ z > d.maxBlock.2.2 then
    throw (.backend "gate block exceeds device limits")
  return ⟨x*y*z,d.mx,d.my,d.mz,wide,d.supports⟩

def boundary (rt : Runtime) (p : Plan) (k start : Nat) (convert : Bool) : Boundary Handle Fault where
  prepare := prepare rt p k start convert
  backend := fun | .backendExecutionFailed detail => .backend detail
  enqueue := fun a dims => if rt.launch k start a dims then .ok () else .error (.backend (launchError (launcher a.op)))

inductive Step where
  | client
  | address
  | check (m : Member)
  | materialize (imag : Bool)
  | allocate (m : Member)
  | staging (m : Member)

def steps (p : Plan) : List Step :=
  let tables : List Member := if diagonalSize p = 0 then [] else [.descriptors,.phase false,.phase true]
  [.client,.address] ++ (members p).map Step.check ++ [.materialize false,.materialize true] ++
  ((members p).filter (fun | .plane _ => true | _ => false)).map Step.allocate ++
  tables.map Step.staging ++ tables.map Step.allocate

def visit (rt : Runtime) (p : Plan) (s : Live Frame Handle) : Step → Except Fault Unit
  | .client => if rt.clientReady then .ok () else .error .unavailable
  | .address => if rt.limits.supports (width p.len [p.len-1]) then .ok () else .error .unsupportedWidth
  | .check m => page rt.limits (bytes p m)
  | .materialize im => reserve rt 0 (.plane (.state,im)) (4*p.len)
  | .staging m => reserve rt 0 m (bytes p m)
  | .allocate m => create rt 0 m (bytes p m) (upload p s.value.exact m)

def checked (n : Nat) (imag : Bool) (t : Transfer) : Except Fault (List Rat) :=
  let plane := if imag then "statevector imaginary" else "statevector real"
  if n*4 ≥ 2^64 then .error (.overflow "readback element count * element size")
  else if t.byteCount ≠ n*4 then .error (.backend (plane ++ " bytes"))
  else if t.address % 4 ≠ 0 then .error (.backend (plane ++ " alignment"))
  else match t.decoded with
    | none => .error (.backend "metal readback decoding failed")
    | some xs => if xs.length = n then .ok xs else .error (.backend (plane ++ " elements"))

theorem checked_size (n : Nat) (im : Bool) (t : Transfer) (xs : List Rat)
    (ok : checked n im t = .ok xs) : xs.length = n := by
  cases im <;> unfold checked at ok <;> dsimp only at ok <;> grind

def fetch (rt : Runtime) (h : Handle) : Except Fault Transfer :=
  match rt.readOne h with
  | some t => .ok t
  | none => .error (.backend "metal readback failed")

def read (rt : Runtime) (n : Nat) (h j : Handle) : Except Fault (List Rat × List Rat) := do
  let r ← fetch rt h
  let i ← fetch rt j
  let re ← checked n false r
  let im ← checked n true i
  return (re,im)

def finish (rt : Runtime) (n : Nat) (want : Bool) (pair : Handle × Handle) :
    Except Fault (Option (List C)) := do
  if !rt.sync pair then throw (.backend "metal synchronization failed")
  if !want then return none
  let (re,im) ← read rt n pair.1 pair.2
  return some (re.zip im)

theorem published (rt : Runtime) (n : Nat) (pair : Handle × Handle) (xs : List C) :
    finish rt n true pair = .ok (some xs) ↔
    rt.sync pair = true ∧ ∃ r i re im,
      rt.readOne pair.1 = some r ∧ rt.readOne pair.2 = some i ∧
      checked n false r = .ok re ∧ checked n true i = .ok im ∧
      re.length = n ∧ im.length = n ∧ xs = re.zip im := by
  cases h : rt.sync pair <;> simp [finish, h, bind, Except.bind]
  unfold read fetch
  cases r : rt.readOne pair.1 <;> simp [bind, Except.bind]
  cases i : rt.readOne pair.2 <;> simp
  rename_i u v
  cases re : checked n false u <;> simp
  cases im : checked n true v <;> simp
  simp [checked_size _ _ _ _ re, checked_size _ _ _ _ im, eq_comm, pure, Except.pure]

theorem no_read (rt : Runtime) (n : Nat) (pair : Handle × Handle) :
    finish rt n false pair = if rt.sync pair then .ok none
      else .error (.backend "metal synchronization failed") := by
  cases h : rt.sync pair <;> simp [finish, h] <;> rfl

def conversions (c : Circuit) := c.gates.filterMap fun
  | .unitary qs _ _ m => if qs.length ≥ 3 then some m.double else none
  | _ => none

def initial (c : Circuit) : Live Frame Handle :=
  ⟨⟨0,0,conversions c,input c⟩,owners⟩

def atFrame (rt : Runtime) (p : Plan) (f : Frame) :=
  boundary rt p (f.ordinal+1) f.cursor (f.conversions.headD false)

def update (f : Frame) (r : Req) : Frame :=
  ⟨f.ordinal+1, f.cursor + (match r with | .diagonal ds => ds.length | _ => 0),
    (match r with | .unitary _ => f.conversions.drop 1 | _ => f.conversions), action f.exact r⟩

def submit (rt : Runtime) (p : Plan) (r : Req) (src dst : Handle × Handle) (f : Frame) :=
  (admit (atFrame rt p f) ⟨r,src,dst,p.len⟩).map fun _ => update f r

def send (rt : Runtime) (a : Arithmetic) (p : Plan) :=
  submit rt p ∘ encode slot (packed a.cast)

def dispatch (rt : Runtime) (a : Arithmetic) (p : Plan) (s : Live Frame Handle) :=
  let requests := (MetalOrigin.selected slot (blocks p.gates p.fused)).flatMap
    (emitted view target (packed a.cast))
  MetalSchedule.tryStages s (requests.map fun r u =>
    (submit rt p r (active u.owners) (destination u.owners r.stage) u.value).map fun v =>
      Live.mk v (MetalSchedule.advance u.owners r.stage))

theorem issued (rt : Runtime) (a : Arithmetic) (p : Plan) (s : Live Frame Handle) :
    dispatch rt a p s = run (send rt a p) s (schedule p) :=
  (transmitted view target slot (packed a.cast) _ s (submit rt p)).symm.trans
    (actual view target _ s _)

def raw (rt : Runtime) (a : Arithmetic) (c : Circuit) :=
  let p := build a c
  DeviceResources.dispatch (steps p) (visit rt) (dispatch rt a) p (initial c)

def result (rt : Runtime) (a : Arithmetic) (c : Circuit) (want : Bool) :=
  (raw rt a c).bind fun out => finish rt (build a c).len want (active out.owners)

theorem completed (rt : Runtime) (a : Arithmetic) (p : Plan) (js : List Work)
    (s out : Live Frame Handle) (ok : run (send rt a p) s js = .ok out) :
    out.value = js.foldl (fun f j => update f (encode slot (packed a.cast) j)) s.value ∧
    out.owners = submittedOwners s.owners (sourceSubmissions s.owners (js.map Job.stage)) := by
  induction js generalizing s with
  | nil => cases ok; exact ⟨rfl,rfl⟩
  | cons j js ih =>
    rw [run, List.map_cons, MetalSchedule.tryStages] at ok
    cases h : admit (atFrame rt p s.value)
        ⟨encode slot (packed a.cast) j, active s.owners, destination s.owners j.stage,p.len⟩ with
    | error e => simp [attempt,send,submit,h,Except.map,Except.bind] at ok
    | ok u =>
      simp only [attempt,send,Function.comp_apply,submit,h,Except.map] at ok
      exact ih _ ok

theorem visit_error (f : Step → Except Fault Unit) (xs : List Step) (e : Fault) :
    HostSnapshot.copies f xs = .error e ↔
      ∃ pre x post, xs = pre ++ x::post ∧ (∀ y ∈ pre, f y = .ok ()) ∧ f x = .error e := by
  induction xs with
  | nil => simp [HostSnapshot.copies]
  | cons x xs ih =>
    constructor
    · intro bad
      rw [HostSnapshot.copies] at bad
      cases h : f x with
      | error err =>
        simp [h] at bad
        exact ⟨[],x,xs,rfl,by simp,by rw [h,bad]⟩
      | ok u =>
        simp only [h] at bad
        have tail : HostSnapshot.copies f xs = .error e := by
          cases t : HostSnapshot.copies f xs <;> simp [t] at bad ⊢
          exact bad
        obtain ⟨pre,y,post,rfl,ok,fail⟩ := ih.mp tail
        exact ⟨x::pre,y,post,rfl,by simpa [h] using ok,fail⟩
    · rintro ⟨pre,y,post,eq,ok,fail⟩
      cases pre with
      | nil =>
        simp at eq
        obtain ⟨rfl,rfl⟩ := eq
        simp [HostSnapshot.copies,fail]
      | cons z pre =>
        simp only [List.cons_append,List.cons.injEq] at eq
        obtain ⟨rfl,rfl⟩ := eq
        have first := ok x (by simp)
        have tail := ih.mpr ⟨pre,y,post,rfl,fun w hw => ok w (by simp [hw]),fail⟩
        rw [HostSnapshot.copies,first]
        simp [tail]

theorem refusal (rt : Runtime) (p : Plan) (f : Frame) (r : Attempt Handle) (e : Fault) :
    admit (atFrame rt p f) r = .error e ↔
    let b := atFrame rt p f
    b.prepare r = .error e ∨ ∃ g, b.prepare r = .ok g ∧
      ((∃ cause, shape g r.len r.op = .error cause ∧ b.backend cause = e) ∨
       ∃ dims, shape g r.len r.op = .ok dims ∧ b.enqueue r dims = .error e) := by
  unfold admit
  generalize atFrame rt p f = b
  cases h : b.prepare r with
  | error => simp [h,bind,Except.bind]
  | ok g =>
    simp only [h,bind,Except.bind,reduceCtorEq,false_or,Except.ok.injEq,exists_eq_left']
    cases shape g r.len r.op <;>
      simp only [Except.mapError,Except.error.injEq,Except.ok.injEq,reduceCtorEq,
        false_and,exists_const,exists_eq_left',or_false] <;> grind

theorem read_error (rt : Runtime) (n : Nat) (pair : Handle × Handle) (e : Fault) :
    finish rt n true pair = .error e ↔
    if rt.sync pair then
      match fetch rt pair.1 with
      | .error bad => bad = e
      | .ok r =>
        match fetch rt pair.2 with
        | .error bad => bad = e
        | .ok i =>
          match checked n false r with
          | .error bad => bad = e
          | .ok _ => checked n true i = .error e
    else .backend "metal synchronization failed" = e := by
  cases h : rt.sync pair
  · simp only [Bool.false_eq_true, ↓reduceIte]; unfold finish; rw [h]; exact Except.error.injEq _ _ |> Iff.of_eq
  simp [finish,h,read,bind,Except.bind,pure,Except.pure]
  cases fetch rt pair.1 <;> simp
  cases fetch rt pair.2 <;> simp
  rename_i r i
  cases checked n false r <;> simp
  cases checked n true i <;> simp

theorem endpoint (rt : Runtime) (a : Arithmetic) (c : Circuit) (want : Bool) :
    let p := build a c
    let s := initial c
    let js := schedule p
    let final := submittedOwners owners (sourceSubmissions owners (js.map Job.stage))
    match HostSnapshot.copies (visit rt p s) (steps p) with
    | .error e => result rt a c want = .error e
    | .ok _ =>
      (∀ e, raw rt a c = .error e ↔ ∃ pre j post u, js = pre ++ j :: post ∧
        run (send rt a p) s pre = .ok u ∧
        admit (atFrame rt p u.value) ⟨encode slot (packed a.cast) j,
          active u.owners, destination u.owners j.stage, p.len⟩ = .error e) ∧
      match raw rt a c with
      | .error e => result rt a c want = .error e
      | .ok out =>
        out.value = js.foldl (fun f j => update f (encode slot (packed a.cast) j)) s.value ∧
        out.owners = final ∧ result rt a c want = finish rt p.len want (active final) := by
  intro p s js final
  unfold result raw DeviceResources.dispatch
  dsimp only
  cases h : HostSnapshot.copies (visit rt (build a c) (initial c)) (steps (build a c)) with
  | error => rfl
  | ok done =>
    simp only [issued]
    refine ⟨fun e => ?_, ?_⟩
    · rw [first_error]
      have fail (b : Boundary Handle Fault) (r : Attempt Handle) (f : Frame) (op : Req) :
          (admit b r).map (fun _ => update f op) = .error e ↔ admit b r = .error e := by
        cases admit b r <;> simp [Except.map]
      simp only [send,Function.comp_apply,submit,p,s,js,fail]
    generalize hr : run (send rt a (build a c)) (initial c) (schedule (build a c)) = resp
    cases resp with
    | error => rfl
    | ok out =>
      obtain ⟨v,b⟩ := completed _ _ _ _ _ _ hr
      exact ⟨v,b,by simp only [Except.bind,b]; rfl⟩

theorem prefix_position (rt : Runtime) (a : Arithmetic) (p : Plan) (before : List Work)
    (s u : Live Frame Handle) (ok : run (send rt a p) s before = .ok u) :
    u.value.ordinal = s.value.ordinal + before.length ∧
    u.value.cursor = s.value.cursor + (before.map count).sum := by
  induction before generalizing s with
  | nil => cases ok; simp
  | cons j js ih =>
    rw [run, List.map_cons, MetalSchedule.tryStages] at ok
    cases h : admit (atFrame rt p s.value)
        ⟨encode slot (packed a.cast) j, active s.owners, destination s.owners j.stage,p.len⟩ with
    | error e => simp [attempt,send,submit,h,Except.map,Except.bind] at ok
    | ok v =>
      simp only [attempt,send,Function.comp_apply,submit,h,Except.map] at ok
      obtain ⟨ordinal,cursor⟩ := ih _ ok
      cases j <;> simp [update,encode,count] at ordinal cursor ⊢ <;> try omega
      rename_i ds
      generalize ds.map (packed a.cast) = ms at cursor
      rcases ms with _ | ⟨_, _ | _⟩ <;> simp [requestChunk] at cursor <;> omega

#print axioms visit_error
#print axioms refusal
#print axioms read_error
#print axioms table_slice
#print axioms prefix_position
#print axioms published
#print axioms no_read
#print axioms endpoint
end MetalEntry
