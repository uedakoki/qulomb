import ShotAdmission
import StateCuda

namespace StateAdmission
open MetalEntry MetalAction MetalOrigin MetalInterval

-- The normal Metal path has its own in-place and fused requests.
theorem metal_first (rt : Runtime) (a : Arithmetic) (c : Circuit)
    (expose : Fault → P) (e : Fault) (pre post : List Step) (bad : Step)
    (order : steps (build a c) = pre ++ bad :: post)
    (ready : ∀ x ∈ pre, visit rt (build a c) (initial c) x = .ok ())
    (failed : visit rt (build a c) (initial c) bad = .error e) :
    (result rt a c true).mapError expose = .error (expose e) := by
  have h := endpoint rt a c true
  dsimp only at h
  rw [(visit_error ..).mpr ⟨pre,bad,post,order,ready,failed⟩] at h
  rw [show result rt a c true = .error e from h]
  rfl

theorem metal_prepare (rt : Runtime) (a : Arithmetic) (c : Circuit)
    (expose : Fault → P) (e : Fault) (pre post : List Work) (bad : Work)
    (u : Live Frame Handle) (done : List Unit)
    (started : HostSnapshot.copies (visit rt (build a c) (initial c)) (steps (build a c)) = .ok done)
    (order : schedule (build a c) = pre ++ bad :: post)
    (ready : run (send rt a (build a c)) (initial c) pre = .ok u)
    (failed : (atFrame rt (build a c) u.value).prepare
      ⟨encode slot (packed a.cast) bad,active u.owners,destination u.owners bad.stage,2^c.n⟩ =
        .error e) :
    (result rt a c true).mapError expose = .error (expose e) := by
  have h := endpoint rt a c true
  dsimp only at h
  rw [started] at h
  have deny := (h.1 e).mpr ⟨pre,bad,post,u,order,ready,(refusal ..).mpr (.inl failed)⟩
  rw [result,deny]
  rfl

abbrev Planes := StateCuda.Planes Rat

def planes (c : Circuit) : Planes :=
  let xs := (List.range (2^c.n)).map (input c)
  (xs.map Prod.fst,xs.map Prod.snd)

theorem lengths (c : Circuit) :
    (planes c).1.length = 2^c.n ∧ (planes c).2.length = 2^c.n := by simp [planes]

-- The bank bit identifies the allocation site, the second bit the component.
abbrev Buffer := Bool × Bool
abbrev Banks := (Buffer × Buffer) × Option (Buffer × Buffer)
def pair (scratch : Bool) : Buffer × Buffer := ((scratch,false),(scratch,true))

inductive Site where
  | upload (imag : Bool) (values : List Rat)
  | empty (imag : Bool)
  | register (imag : Bool)

def sites : Option Planes → List Site
  | some x => [.upload false x.1,.upload true x.2]
  | none => [.empty false,.empty true,.register false,.register true]

abbrev Error (E : Type) := StateCuda.Fault (E ⊕ Fault)

def alloc (test : Site → Nat → Bool) (s : Site) (bytes : Nat) : Except (Error E) Site :=
  if test s bytes then .ok s else .error (.reached (.inr (.allocation (2*bytes))))

def acquire (test : Site → Nat → Bool) (len : Nat) (x : Option Planes) :
    Except (Error E) (Buffer × Buffer) :=
  if 8*len > 2^64-1 then .error .sizeOverflow else
    (ShotAcquire.acquire (fun _ => 4*len) (alloc test)
      (fun _ => .ok (pair x.isNone)) (sites x) []).1

theorem charged (test : Site → Nat → Bool) (len : Nat) (x : Option Planes)
    (pre post : List Site) (bad : Site) (fits : 8*len ≤ 2^64-1)
    (order : sites x = pre ++ bad :: post) (ready : ∀ s ∈ pre, test s (4*len) = true)
    (failed : test bad (4*len) = false) :
    (acquire test len x : Except (Error E) _) =
      .error (.reached (.inr (.allocation (8*len)))) := by
  rw [acquire,ite_eq_right (Nat.not_lt.mpr fits),order]
  rw [ShotAcquire.allocation_failure _ _ _ id pre post bad
    (fun _ => .reached (.inr (.allocation (8*len))))
    (fun s hs => by simp [alloc,ready s hs]) (by simp [alloc,failed]; omega)]

-- Fused target matrices are the planner's actual ordered outputs.
abbrev Op := Source ⊕ (Nat × FusedMetal.Matrix)
structure Launch where
  device : Nat → Banks → ShotGate.Device
  fused : Nat → Banks → Nat → Nat → FusedMetal.Matrix → Except Fault Unit

def issue (a : Arithmetic) (d : Launch) (n i : Nat) (b : Banks) : Op → Except Fault Banks
  | .inr (q,m) => (d.fused i b (2^n) q m).map fun _ => b
  | .inl g =>
    (ShotGate.typedGate a (d.device i b) .cuda g ⟨64,n,1,2^n,0⟩).bind fun _ =>
      if (ShotGate.arity g).any (· ≥ 2) then
        match b.2 with
        | some next => .ok (next,some b.1)
        | none => .error (.backend "CUDA unitary scratch buffers were not preallocated")
      else .ok b

def execute (a : Arithmetic) (d : Launch) (n : Nat) : List Op → Nat → Banks → Except Fault Banks
  | [], _, b => .ok b
  | op :: ops, i, b => (issue a d n i b op).bind (execute a d n ops (i+1))

theorem append (a : Arithmetic) (d : Launch) (n : Nat) (xs ys : List Op) (i : Nat) (b : Banks) :
    execute a d n (xs ++ ys) i b =
      (execute a d n xs i b).bind (execute a d n ys (i+xs.length)) := by
  induction xs generalizing i b with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append,execute,List.length_cons]
    cases issue a d n i b x <;> simp [Except.bind,ih,Nat.add_assoc,Nat.add_comm 1]

-- E keeps native validation errors outside the device fault vocabulary.
structure Input (E C P : Type) where
  zero : E
  tooWide : Nat → E
  normAccepted : List Rat → Bool
  invalidNorm : E
  castWord : Rat → ShotGate.Word
  invalidGate : Nat → Source → E
  context : Unit → Except (Error E) C
  page : C → Except (Error E) Nat
  test : C → Site → Nat → Bool
  lower : List Source → List Op
  launch : C → Launch
  fence : C → Buffer × Buffer → Except (Error E) Unit
  read : C → Nat → Buffer × Buffer → Except (Error E) Planes
  reserve : Nat → Except (Error E) Unit
  expose : Error E → P

variable {E C P : Type} (q : Input E C P) (a : Arithmetic) (c : Circuit)

def validate : Except E Unit := do
  if c.n = 0 then throw q.zero
  if c.n ≥ 64 then throw (q.tooWide c.n)
  -- Circuit carries already materialized finite f32 components as rationals.
  let x := planes c
  if !q.normAccepted (x.1 ++ x.2) then throw q.invalidNorm
  StateCuda.walk (fun g => if ShotGate.gateCheck .cuda q.castWord c.n g then .ok ()
    else .error (q.invalidGate c.n g)) c.gates

def ops (gs : List Source) (fused : Bool) :=
  if fused then q.lower gs else gs.map (Sum.inl : Source → Op)

def route : StateCuda.Route Rat Source C Buffer (E ⊕ Fault) P where
  prepare := ((validate q c).mapError fun e => .reached (.inl e)).map fun _ =>
    (2^c.n,planes c,c.gates)
  context := q.context
  page := q.page
  upload := fun ctx x => acquire (q.test ctx) (2^c.n) (some x)
  scratch := fun ctx len => acquire (q.test ctx) len none
  dispatch := fun ctx gs fused b s =>
    ((execute a (q.launch ctx) c.n (ops q gs fused) 0 (b,s)).map Prod.fst).mapError
      fun e => .reached (.inr e)
  fence := q.fence
  read := q.read
  reserve := q.reserve
  translate := q.expose

def cuda :=
  let r := route q a c
  (r.prepare.bind (StateCuda.sourceExecution r ShotGate.arity (2^64-1) c.fused)).mapError r.translate

def start : Except (Error E) (C × Banks) := do
  (validate q c).mapError fun e => .reached (.inl e)
  let ctx ← q.context ()
  let cap ← q.page ctx
  StateCuda.checkedPage (2^64-1) cap [4*2^c.n]
  StateCuda.walk (fun g => StateCuda.checkedPage (2^64-1) cap
    ((ShotGate.arity g).toList.flatMap StateCuda.unitary)) c.gates
  let b ← acquire (q.test ctx) (2^c.n) (some (planes c))
  let s ← if c.gates.any (fun g => (ShotGate.arity g).any (· ≥ 2)) then
    (acquire (q.test ctx) (2^c.n) none).map some else .ok none
  return (ctx,b,s)

theorem handoff :
    cuda q a c = (match start q c with
      | .error e => Except.error e
      | .ok (ctx,b) =>
        match execute a (q.launch ctx) c.n (ops q c.gates c.fused) 0 b with
        | .error e => .error (.reached (.inr e))
        | .ok out => (q.fence ctx out.1).bind fun _ => q.read ctx (2^c.n) out.1).mapError q.expose := by
  unfold cuda start
  dsimp only [route,Bind.bind,Pure.pure]
  cases validate q c with
  | error => rfl
  | ok =>
    simp only [Except.mapError,Except.map,Except.bind,StateCuda.sourceExecution,StateCuda.admission]
    cases q.context () with
    | error => rfl
    | ok ctx =>
      simp only
      cases q.page ctx with
      | error => rfl
      | ok cap =>
        simp only
        cases (StateCuda.checkedPage (2^64-1) cap [4*2^c.n] : Except (Error E) Unit) with
        | error => rfl
        | ok =>
          simp only
          cases (StateCuda.walk (fun g => StateCuda.checkedPage (2^64-1) cap
            ((ShotGate.arity g).toList.flatMap StateCuda.unitary)) c.gates : Except (Error E) Unit) with
          | error => rfl
          | ok =>
            simp only
            cases (acquire (q.test ctx) (2^c.n) (some (planes c)) : Except (Error E) _) with
            | error => rfl
            | ok b =>
              simp only
              split_ifs
              · cases (acquire (q.test ctx) (2^c.n) none : Except (Error E) _) with
                | error => rfl
                | ok s =>
                  simp only [Except.pure]
                  cases execute a (q.launch ctx) c.n (ops q c.gates c.fused) 0 (b,some s) <;> rfl
              · simp only [Except.pure]
                cases execute a (q.launch ctx) c.n (ops q c.gates c.fused) 0 (b,none) <;> rfl

theorem upload_error (ctx : C) (cap : Nat) (pre post : List Site) (bad : Site)
    (valid : validate q c = .ok ()) (client : q.context () = .ok ctx)
    (limit : q.page ctx = .ok cap)
    (pages : (StateCuda.admit ShotGate.arity (2^c.n) (2^64-1) cap c.gates :
      Except (Error E) Unit) = .ok ())
    (fits : 8*2^c.n ≤ 2^64-1)
    (order : sites (some (planes c)) = pre ++ bad :: post)
    (ready : ∀ s ∈ pre, q.test ctx s (4*2^c.n) = true)
    (failed : q.test ctx bad (4*2^c.n) = false) :
    cuda q a c = .error (q.expose (.reached (.inr (.allocation (8*2^c.n))))) := by
  have deny := charged (E := E) _ _ _ pre post bad fits order ready failed
  unfold cuda
  dsimp only [route]
  rw [valid]
  simp only [Except.mapError,Except.map,Except.bind,StateCuda.sourceExecution,client,limit,pages,deny]

theorem first_gate (ctx : C) (b u : Banks) (pre post : List Op) (g : Source) (e : Fault)
    (started : start q c = .ok (ctx,b))
    (order : ops q c.gates c.fused = pre ++ .inl g :: post)
    (ready : execute a (q.launch ctx) c.n pre 0 b = .ok u)
    (failed : ShotGate.typedGate a ((q.launch ctx).device pre.length u) .cuda g
      ⟨64,c.n,1,2^c.n,0⟩ = .error e) :
    cuda q a c = .error (q.expose (.reached (.inr e))) := by
  rw [handoff,started]
  simp only [order,append,ready,Except.bind,Nat.zero_add,execute,issue,failed,Except.mapError]

#print axioms metal_first
#print axioms metal_prepare
#print axioms charged
#print axioms upload_error
#print axioms handoff
#print axioms first_gate
end StateAdmission
