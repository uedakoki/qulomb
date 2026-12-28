import ShotGate
import ShotAcquire

namespace ShotGate
open MetalNumeric MetalEntry MetalAction GpuAdjacentConditional GpuShotTrajectory
open MixedSeed (Planes)

-- Source is the typed, constructed circuit: paired Pauli axes, finite
-- scalar parameters and validated matrix storage, before execution narrowing.
def wires : Source → List Nat
  | .named q _ => [q]
  | .global _ => [0]
  | .cz c q | .cnot c q _ | .swap c q _ => [c,q]
  | .toffoli c d q _ => [c,d,q]
  | .pauli xs | .rotation xs _ => xs.map Prod.fst
  | .controlled cs q .. => cs ++ [q]
  | .unitary qs .. => qs

def nonempty : Source → Bool
  | .controlled cs .. => !cs.isEmpty
  | .pauli xs | .rotation xs _ => !xs.isEmpty
  | _ => true

def circuitOK (n : Nat) (g : Source) :=
  nonempty g && decide (wires g).Nodup && (wires g).all (· < n)

def doublePayload : Source → Bool
  | .unitary _ _ _ m => m.double
  | _ => false

-- Only explicit binary64 matrices require this additional capability pass.
def coefficientsOK (castWord : Rat → Word) : Source → Bool
  | .unitary qs _ _ m =>
    !m.double || [m.re,m.im].all fun plane =>
      (List.range ((2^qs.length)^2)).all fun k =>
        (decode (castWord (plane k))).isSome
  | _ => true

theorem accepted (n : Nat) (g : Source) :
    circuitOK n g = true ↔ nonempty g = true ∧ (wires g).Nodup ∧
      ∀ q ∈ wires g, q < n := by
  simp [circuitOK,List.all_eq_true,and_assoc]

theorem narrowed (castWord : Rat → Word) (qs : List Nat) (nd live) (m : Payload)
    (wide : m.double = true) :
    coefficientsOK castWord (.unitary qs nd live m) = true ↔
      ∀ k < (2^qs.length)^2, ∀ im,
        (decode (castWord (selectPlane im (m.atCell k)))).isSome = true := by
  simp [coefficientsOK,wide,List.all_eq_true,Payload.atCell,
    Bool.forall_bool,selectPlane,forall_and]

-- Separate constructors prevent a control from being exchanged with a
-- target or a full-width operation from being silently replaced by a pair.
inductive Command where
  | pair (q : Nat)
  | toggle (cs : List Nat) (q : Nat)
  | cz (c q : Nat)
  | swap (x y : Nat)
  | control (cs : List Nat) (q : Nat)
  | rotation (xs : Sites)
  | dense (qs : List Nat)
  | invalid

def command : Req → Command
  | .single (.pair g) => .pair g.1
  | .single (.toggle cs q ..) => .toggle cs q
  | .single (.cz c q) => .cz c q
  | .single (.swap x y _) => .swap x y
  | .single (.control cs q ..) => .control cs q
  | .single (.rotation xs ..) => .rotation xs
  | .unitary (.unitary qs _) => .dense qs
  | _ => .invalid

def commands (b : Backend) : Source → List Command
  | .named q _ => [.pair q]
  | .global _ => [.pair 0]
  | .cz c q => [.cz c q]
  | .cnot c q _ => [.toggle [c] q]
  | .toffoli c d q _ => [.toggle [c,d] q]
  | .swap x y _ => [.swap x y]
  | .controlled cs q .. => [.control cs q]
  | .rotation xs _ => [.rotation xs]
  | .pauli xs => xs.map fun x => .pair x.1
  | .unitary qs .. => match b, qs with
    | .cuda, [q] => [.pair q]
    | _, _ => [.dense qs]

theorem routed (a : Arithmetic) (b : Backend) (g : Source) :
    (requests (gateView a b g)).map command = commands b g := by
  cases g with
  | unitary qs nd live m =>
    rcases qs with _ | ⟨q, _ | ⟨t,ts⟩⟩ <;> cases b <;> rfl
  | pauli xs => simp [requests,gateView,classify,view,commands,List.map_map,Function.comp_def,command]
  | _ => rfl

theorem work_order (a : Arithmetic) (b : Backend) (g : Source) (len : Nat) :
    (requests (gateView a b g)).map (fun r => NativeRawGrid.work (task r) len) =
      (commands b g).map (fun c => match c with
        | .pair _ => len / 2
        | _ => len) := by
  cases g with
  | unitary qs nd live m =>
    rcases qs with _ | ⟨q, _ | ⟨t,ts⟩⟩ <;> cases b <;> rfl
  | pauli xs =>
    simp [requests,gateView,classify,view,commands,List.map_map,Function.comp_def,task,
      NativeRawGrid.work]
  | _ => rfl

def Command.pins : Command → List Nat
  | .pair q => [q]
  | .toggle cs q | .control cs q => cs ++ [q]
  | .cz c q | .swap c q => [c,q]
  | .rotation xs => xs.map Prod.fst
  | .dense qs => qs
  | .invalid => []

theorem ordered (a : Arithmetic) (b : Backend) (g : Source) :
    ((requests (gateView a b g)).map command).flatMap Command.pins = wires g := by
  rw [routed]
  cases g with
  | unitary qs nd live m =>
    rcases qs with _ | ⟨q, _ | ⟨t,ts⟩⟩ <;> cases b <;> simp [commands,Command.pins,wires]
  | pauli xs =>
    simp only [commands,wires]
    induction xs <;> simp_all [Command.pins]
  | _ => simp [commands,Command.pins,wires]

theorem valid_request (a : Arithmetic) (b : Backend) (g : Source) (n : Nat)
    (valid : circuitOK n g = true) (r : Req) (mem : r ∈ requests (gateView a b g)) :
    (∀ q ∈ (command r).pins, q < n) ∧ targetsFit n r = true := by
  have pins (q) (hq : q ∈ (command r).pins) : q < n := by
    apply ((accepted n g).mp valid).2.2
    rw [← ordered a b g]
    exact List.mem_flatMap.mpr ⟨_,List.mem_map_of_mem mem,hq⟩
  refine ⟨pins,?_⟩
  have form : (∃ t, r = .single t) ∨ (∃ t, r = .unitary t) := by
    cases h : gateView a b g <;> rw [h,requests] at mem
    · exact .inl ⟨_,List.mem_singleton.mp mem⟩
    · obtain ⟨t,_,eq⟩ := List.mem_map.mp mem
      exact .inl ⟨t,eq.symm⟩
    · exact .inr ⟨_,List.mem_singleton.mp mem⟩
  rcases form with ⟨t,rfl⟩ | ⟨t,rfl⟩ <;> cases t <;>
    simp_all [targetsFit,command,Command.pins,List.all_eq_true]

theorem storage (a : Arithmetic) (b : Backend) (g : Source) (n : Nat)
    (valid : circuitOK n g = true) (r : Req) (mem : r ∈ requests (gateView a b g))
    (p : Plan) (len : p.len = 2^n) : operands p 0 r := by
  apply operands_fit n p len 0 r (valid_request a b g n valid r mem).2
  cases h : gateView a b g <;> rw [h,requests] at mem
  · rw [List.mem_singleton.mp mem]; simp [span]
  · obtain ⟨t,_,rfl⟩ := List.mem_map.mp mem
    simp [span]
  · rw [List.mem_singleton.mp mem]; simp [span]

-- Metal defers the matrix pass to plan capability validation. CUDA runs
-- it during preflight. The caller retains its own typed failure mapping.
def gateCheck (b : Backend) (castWord : Rat → Word) (n : Nat) (g : Source) :=
  circuitOK n g && match b with
    | .metal => true
    | .cuda => coefficientsOK castWord g

def capability (b : Backend) (castWord : Rat → Word) (g : Source) :=
  match b with
  | .metal => coefficientsOK castWord g
  | .cuda => true

theorem passes (b : Backend) (castWord : Rat → Word) (n : Nat) (g : Source) :
    (gateCheck b castWord n g && capability b castWord g) = true ↔
      (nonempty g = true ∧ (wires g).Nodup ∧ ∀ q ∈ wires g, q < n) ∧
      coefficientsOK castWord g = true := by
  rw [← accepted]
  cases b <;> simp [gateCheck,capability]

-- Relative handles denote the current shot view, never the initial owner.
abbrev Port := Bool × Bool -- scratch, imaginary

-- Matrix precision belongs to the original gate, before stored coefficients
-- erase the distinction between a borrowed and a converted plane.
structure ShotAttempt extends Attempt Port where
  convert : Bool

instance : Coe ShotAttempt (Attempt Port) := ⟨ShotAttempt.toAttempt⟩

def attempt (b : Backend) (g : Source) (l : Layout) (r : Req) : ShotAttempt :=
  let route := nativeRoute b ((arity g).elim .inPlace .unitary)
  ⟨⟨r,((false,false),(false,true)),((route.reWrite,false),(route.imWrite,true)),2^l.n⟩,
    doublePayload g⟩

def extent (len : Nat) : Req → Nat
  | .unitary (.unitary qs _) => max len ((2^qs.length)^2)
  | _ => len

inductive Site where
  | convert (imag : Bool)
  | masks (high : Bool)
  | lanes
  | page (matrix : Bool)
  | staging (member : Member)
  | upload (member : Member)
  | register (member : Member)
  deriving DecidableEq

-- The local byte count and the CoreError payload need not be equal.
-- CUDA catch_resource_stage charges all four device buffers on failure.
structure Claim where
  site : Site
  bytes : Nat
  denied : Fault
  deriving DecidableEq

def hostClaim (s : Site) (n : Nat) : Claim := ⟨s,n,.allocation n⟩

def cudaBytes (k : Nat) := 2 * matrixBytes k + 2 * (4*k)

def resources (b : Backend) (t : ShotAttempt) : List Claim :=
  match t.op with
  | .unitary (.unitary qs _) =>
    let k := qs.length
    let m := matrixBytes k
    let w := 4*k
    let planes : List (Member × Nat) :=
      [(.matrix false,m),(.matrix true,m),(.targets false,w),(.targets true,w)]
    let copied := if t.convert then [hostClaim (.convert false) m,hostClaim (.convert true) m] else []
    copied ++ match b with
    | .metal =>
      [hostClaim (.masks false) w,hostClaim (.masks true) w,hostClaim .lanes (8*k),
       ⟨.page true,m,.overflow "unitary matrix upload bytes"⟩,
       ⟨.page false,w,.overflow "unitary target mask upload bytes"⟩] ++
      planes.map fun (member,n) => ⟨.upload member,n,.backend "metal buffer creation failed"⟩
    | .cuda =>
      let claim := fun site n => Claim.mk site n (.allocation (cudaBytes k))
      [claim .lanes (8*k),claim (.masks false) w,claim (.masks true) w] ++
      planes.flatMap fun (member,n) =>
        [claim (.staging member) n,claim (.upload member) n,claim (.register member) n]
  | .single (.rotation xs ..) =>
    match b with | .metal => [hostClaim .lanes (8*xs.length)] | .cuda => []
  | _ => []

structure Device where
  limits : Backend → Grid
  memory : MetalEntry.Limits
  prepare : Backend → Layout → ShotAttempt → Site → Nat → Bool
  enqueue : Backend → Layout → Attempt Port → Shape → Except String Unit

def gridFor (d : Device) (b : Backend) (t : Attempt Port) :=
  { d.limits b with wide := decide (2^32 ≤ extent t.len t.op) }

-- Receipts track the completed prefix, not simultaneous device residency.
def claimAt (d : Device) (b : Backend) (l : Layout) (t : ShotAttempt)
    (c : Claim) (n : Nat) : Except Fault Site := do
  match c.site with
  | .page _ =>
    if n ≥ 2^64 then throw c.denied
    MetalEntry.page d.memory n
  | _ =>
    -- For CUDA the checked total precedes the first upload-side allocation,
    -- after the optional f64 conversion. Other sums are preflighted by the plan.
    match b, c.site, t.op with
    | .cuda, .lanes, .unitary (.unitary qs _) =>
      if cudaBytes qs.length ≥ 2^64 then throw (.overflow "CUDA unitary resource buffers")
    | _, _, _ => pure ()
    if !d.prepare b l t c.site n then throw c.denied
  return c.site

def acquireAt (d : Device) (b : Backend) (l : Layout) (t : ShotAttempt) :=
  ShotAcquire.acquire Claim.bytes (claimAt d b l t) (fun _ => .ok ()) (resources b t) []

def reserve (d : Device) (b : Backend) (l : Layout) (t : ShotAttempt) :=
  (acquireAt d b l t).1

theorem first_claim (d : Device) (b : Backend) (l : Layout) (t : ShotAttempt)
    (front tail : List Claim) (bad : Claim) (err : Fault)
    (order : resources b t = front ++ bad :: tail)
    (prior : ∀ c ∈ front, claimAt d b l t c c.bytes = .ok c.site)
    (failed : claimAt d b l t bad bad.bytes = .error err) :
    acquireAt d b l t = (.error err,(front.map Claim.site).reverse) := by
  unfold acquireAt
  rw [order]
  exact ShotAcquire.allocation_failure Claim.bytes _ _ Claim.site front tail bad
    (fun _ => err) prior failed

-- checked_gate_grid on CUDA checks the final (possibly widened) grid only.
def initialWidth (b : Backend) (g : Source) (r : Req) : Bool :=
  match b, g, r with
  | .cuda, .global _, _ | .cuda, .pauli _, _ | .cuda, _, .single (.rotation ..)
  | .cuda, _, .single (.control ..) => false
  | _, _, _ => true

def prepareGrid (d : Device) (b : Backend) (g : Source) (l : Layout) (t : Attempt Port) :
    Except Fault Grid := do
  reserve d b l ⟨t,doublePayload g⟩
  let grid := gridFor d b t
  if initialWidth b g t.op && !grid.supports grid.wide then
    throw (match b with
      | .metal => .unsupportedWidth
      | .cuda => .backend "CUDA backend does not support the requested logical address width")
  return grid

def boundary (d : Device) (b : Backend) (g : Source) (l : Layout) : Boundary Port Fault where
  prepare := prepareGrid d b g l
  backend := fun | .backendExecutionFailed detail => .backend detail
  enqueue := fun t dims => (d.enqueue b l t dims).mapError Fault.backend

def typedIssue (d : Device) (b : Backend) (g : Source) (l : Layout) (r : Req) :=
  admit (boundary d b g l) (attempt b g l r).toAttempt

def deviceIssue (d : Device) : Issue := fun b g l r =>
  (typedIssue d b g l r).mapError (fun _ => ())

def physical (d : Device) (b : Backend) (g : Source) (l : Layout) (r : Req) :=
  let t := attempt b g l r
  reserve d b l t = .ok () ∧
    (initialWidth b g r = true → (gridFor d b t).supports (gridFor d b t).wide = true) ∧ ∃ dims,
    shape (gridFor d b t) (2^l.n) r = .ok dims ∧ d.enqueue b l t dims = .ok ()

theorem typed_iff (d : Device) (b : Backend) (g : Source) (l : Layout) (r : Req) :
    typedIssue d b g l r = .ok () ↔ physical d b g l r := by
  rw [typedIssue,admitted]
  have mapped (z : Except String Unit) : z.mapError Fault.backend = .ok () ↔ z = .ok () := by
    cases z <;> simp [Except.mapError]
  simp only [boundary,physical,prepareGrid,mapped]
  have same : (⟨(attempt b g l r).toAttempt,doublePayload g⟩ : ShotAttempt) = attempt b g l r := rfl
  rw [same]
  cases hp : reserve d b l (attempt b g l r) with
  | error => simp [bind,Except.bind]
  | ok =>
    simp only [bind,Except.bind]
    generalize gridFor d b (attempt b g l r) = grid
    cases hi : initialWidth b g r <;> cases hs : grid.supports grid.wide <;>
      simp [attempt,hi,pure,Except.pure,throw]

-- One fault-bearing traversal. Its success projection is consumed by the
-- older measurement protocol, which has no native fault payload.
def issueList (d : Device) (b : Backend) (g : Source) (l : Layout) :
    List Req → Except Fault Unit
  | [] => .ok ()
  | r :: rs => typedIssue d b g l r >>= fun _ => issueList d b g l rs

def typedGate (a : Arithmetic) (d : Device) (b : Backend) (g : Source) (l : Layout) :=
  issueList d b g l (requests (gateView a b g))

theorem first_issue (a : Arithmetic) (d : Device) (b : Backend) (g : Source) (l : Layout)
    (front tail : List Req) (bad : Req) (e : Fault)
    (order : requests (gateView a b g) = front ++ bad :: tail)
    (prior : ∀ r ∈ front, physical d b g l r)
    (failed : typedIssue d b g l bad = .error e) :
    typedGate a d b g l = .error e := by
  rw [typedGate,order]
  clear order
  induction front with
  | nil => simp [issueList,failed,bind,Except.bind]
  | cons r rs ih =>
    rw [List.cons_append,issueList,(typed_iff ..).mpr (prior r (by simp))]
    exact ih (fun t ht => prior t (List.mem_cons_of_mem _ ht))

theorem project_gate (a : Arithmetic) (d : Device) (b : Backend) (g : Source) (l : Layout) :
    (typedGate a d b g l).isOk =
      (requests (gateView a b g)).all (fun r => (deviceIssue d b g l r).isOk) := by
  unfold typedGate
  generalize requests (gateView a b g) = rs
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    cases h : typedIssue d b g l r <;>
      simp [issueList,deviceIssue,h,bind,Except.bind,Except.mapError,Except.isOk,Except.toBool] at *
    exact ih

-- Erasure commutes with the actual fold that writes the planes. In
-- particular a failed acquisition cannot publish a partial gate result.
theorem project_launch (a : Arithmetic) (op : Ops) (d : Device) (b : Backend)
    (g : Source) (l : Layout) (p : Planes) :
    launch a op (deviceIssue d) b g l p =
      ((typedGate a d b g l).map (fun _ => output a op b g l p)).mapError (fun _ => ()) := by
  unfold launch typedGate output
  generalize requests (gateView a b g) = rs
  induction rs generalizing p with
  | nil => rfl
  | cons r rs ih =>
    rw [List.foldlM_cons,issueList,List.foldl_cons]
    cases h : typedIssue d b g l r with
    | error e => simp [deviceIssue,h,bind,Except.bind,Except.mapError,Except.map]
    | ok u =>
      change ((typedIssue d b g l r).mapError (fun _ => ()) |>.map
        (fun _ => store op l p r)) >>= _ = _
      rw [h]
      exact ih (store op l p r)

theorem denied_prepare (d : Device) (b : Backend) (g : Source) (l : Layout) (r : Req)
    (e : Fault) (denied : reserve d b l (attempt b g l r) = .error e) :
    typedIssue d b g l r = .error e := by
  have prep : prepareGrid d b g l (attempt b g l r) = .error e := by
    unfold prepareGrid
    change (reserve d b l (attempt b g l r) >>= _) = _
    rw [denied]; rfl
  rw [typedIssue,admit]
  simp only [boundary,prep,bind,Except.bind]

theorem acquisition_failure (a : Arithmetic) (d : Device) (b : Backend) (g : Source)
    (l : Layout) (r : Req) (pre post : List Req) (before after : List Claim)
    (bad : Claim) (e : Fault)
    (order : requests (gateView a b g) = pre ++ r :: post)
    (prior : ∀ cmd ∈ pre, physical d b g l cmd)
    (steps : resources b (attempt b g l r) = before ++ bad :: after)
    (ready : ∀ c ∈ before, claimAt d b l (attempt b g l r) c c.bytes = .ok c.site)
    (failed : claimAt d b l (attempt b g l r) bad bad.bytes = .error e) :
    typedGate a d b g l = .error e ∧
      (acquireAt d b l (attempt b g l r)).2 = (before.map Claim.site).reverse := by
  have h := first_claim d b l _ before after bad e steps ready failed
  exact ⟨first_issue a d b g l pre post r e order prior
    (denied_prepare d b g l r e (congrArg Prod.fst h)),congrArg Prod.snd h⟩

theorem width_failure (d : Device) (g : Source) (l : Layout) (r : Req)
    (ready : reserve d .metal l (attempt .metal g l r) = .ok ())
    (unsupported : let grid := gridFor d .metal (attempt .metal g l r)
                  grid.supports grid.wide = false) :
    typedIssue d .metal g l r = .error .unsupportedWidth := by
  have prep : prepareGrid d .metal g l (attempt .metal g l r) = .error .unsupportedWidth := by
    unfold prepareGrid
    change (reserve d .metal l (attempt .metal g l r) >>= _) = _
    rw [ready]
    simp [bind,Except.bind,initialWidth,unsupported,throw]
    rfl
  rw [typedIssue,admit]
  simp only [boundary,prep,bind,Except.bind]

-- Conversion precedes backend-specific preparation. An imaginary-plane
-- refusal is reached only after the real plane was successfully reserved.
theorem conversion_failure (d : Device) (b : Backend) (g : Source) (l : Layout)
    (qs : List Nat) (values : FusedMetal.Wide.State) (wide : doublePayload g = true)
    (im : Bool)
    (prior : let t := attempt b g l (.unitary (.unitary qs values))
             im = true → d.prepare b l t (.convert false) (matrixBytes qs.length) = true)
    (failed : let t := attempt b g l (.unitary (.unitary qs values))
              d.prepare b l t (.convert im) (matrixBytes qs.length) = false) :
    typedIssue d b g l (.unitary (.unitary qs values)) =
      .error (.allocation (matrixBytes qs.length)) := by
  apply denied_prepare
  let t := attempt b g l (.unitary (.unitary qs values))
  let n := matrixBytes qs.length
  have head : ∃ rest, resources b t =
      hostClaim (.convert false) n :: hostClaim (.convert true) n :: rest := by
    simp [resources,t,attempt,wide,n]
  obtain ⟨rest,h⟩ := head
  change (acquireAt d b l t).1 = _
  unfold acquireAt
  rw [h]
  change d.prepare b l t (.convert im) n = false at failed
  cases im with
  | false =>
    simp only [ShotAcquire.acquire,hostClaim,claimAt,failed,bind,Except.bind,pure,Except.pure]
    rfl
  | true =>
    have ok : d.prepare b l t (.convert false) n = true := prior rfl
    simp only [ShotAcquire.acquire,hostClaim,claimAt,ok,failed,bind,Except.bind,pure,Except.pure]
    rfl

-- A denied mask reservation is local to arity words, while the native
-- exception reports both matrix planes and both mask buffers. No conditions
-- on subsequent uploads, grid checks or enqueue are required.
theorem cuda_mask_failure (a : Arithmetic) (d : Device) (l : Layout)
    (x y : Nat) (qs : List Nat) (nd live) (m : Payload) (borrowed : m.double = false)
    (fits : cudaBytes (x::y::qs).length < 2^64)
    (denied : let g := Source.unitary (x::y::qs) nd live m
              let r := MetalInterval.Request.unitary (Atom.unitary (x::y::qs) (m.stored a))
              d.prepare .cuda l (attempt .cuda g l r) .lanes (8*(x::y::qs).length) = false) :
    let k := (x::y::qs).length
    typedGate a d .cuda (.unitary (x::y::qs) nd live m) l =
      .error (.allocation (2 * matrixBytes k + 2 * (4*k))) := by
  let g := Source.unitary (x::y::qs) nd live m
  let r : Req := .unitary (.unitary (x::y::qs) (m.stored a))
  let k := (x::y::qs).length
  let t := attempt .cuda g l r
  have stopped : reserve d .cuda l t = .error (.allocation (cudaBytes k)) := by
    have head : ∃ rest, resources .cuda t =
        ⟨.lanes,8*k,.allocation (cudaBytes k)⟩ :: rest := by
      simp [resources,t,attempt,g,r,doublePayload,borrowed,k]
    obtain ⟨rest,eq⟩ := head
    have miss : claimAt d .cuda l t ⟨.lanes,8*k,.allocation (cudaBytes k)⟩ (8*k) =
        .error (.allocation (cudaBytes k)) := by
      change d.prepare .cuda l t .lanes (8*k) = false at denied
      have op : t.op = r := rfl
      have fit : ¬ cudaBytes (x::y::qs).length ≥ 2^64 := Nat.not_le.mpr fits
      simp only [claimAt,op,r,fit,ite_false,bind,Except.bind,pure,Except.pure,denied]
      rfl
    unfold reserve acquireAt
    rw [eq,ShotAcquire.acquire,miss]
  exact first_issue a d .cuda g l [] [] r _ rfl (by simp)
    (denied_prepare d .cuda g l r _ stopped)

theorem issue_iff (d : Device) (b : Backend) (g : Source) (l : Layout) (r : Req) :
    deviceIssue d b g l r = .ok () ↔ physical d b g l r := by
  rw [← typed_iff,deviceIssue]
  cases typedIssue d b g l r <;> simp [Except.mapError]

theorem issued_iff (a : Arithmetic) (op : Ops) (d : Device) (b : Backend) (g : Source)
    (l : Layout) (p : Planes) :
    launch a op (deviceIssue d) b g l p = .ok (output a op b g l p) ↔
      ∀ r ∈ requests (gateView a b g), physical d b g l r := by
  constructor
  · intro ok r mem
    exact (issue_iff ..).mp ((handoff ok).1 r mem)
  unfold launch output
  generalize requests (gateView a b g) = rs
  induction rs generalizing p with
  | nil => intro; rfl
  | cons r rs ih =>
    intro valid
    have ok := (issue_iff ..).mpr (valid r (by simp))
    rw [List.foldlM_cons,ok,List.foldl_cons]
    exact ih _ (fun t ht => valid t (List.mem_cons_of_mem _ ht))

-- Any subset of target/control bits (including each Pauli mask) fits the
-- state width. A dense matrix may still force the wider address type.
theorem mask_width (a : Arithmetic) (b : Backend) (g : Source) (n : Nat)
    (valid : circuitOK n g = true) (r : Req) (mem : r ∈ requests (gateView a b g))
    (qs : List Nat) (subset : qs ⊆ (command r).pins) (k : Nat) (hk : k < 64) :
    ((mask qs).getLsbD k = true ↔ k ∈ qs) ∧
    ((mask qs).getLsbD k = true → k < n ∧ (32 ≤ k → 2^32 ≤ extent (2^n) r)) := by
  refine ⟨mask_bit qs k hk,fun bit => ?_⟩
  have lt := (valid_request a b g n valid r mem).1 k (subset ((mask_bit qs k hk).mp bit))
  refine ⟨lt,fun high => ?_⟩
  have width : 2^32 ≤ (2:Nat)^n := Nat.pow_le_pow_right (by decide) (by omega)
  apply width.trans
  unfold extent
  split <;> simp

-- Reduce the grid premise to the reported axis limits and address support.
-- The grid theorem supplies the padding check, including a late U64 upgrade.
theorem geometry (grid : Grid) (n : Nat) (r : Req) (positive : 0 < n) (width : n < 64)
    (u : 0 < grid.units) (fits : grid.units ≤ 2^64)
    (mx : 0 < grid.mx) (my : 0 < grid.my) (mz : 0 < grid.mz)
    (x32 : grid.mx < 2^32) (y32 : grid.my < 2^32) (z32 : grid.mz < 2^32) :
    let w := NativeRawGrid.work (task r) (2^n)
    let (x,y,z) := NativeRawGrid.selected RawGrid.needed w grid.units grid.mx grid.my
    let wide := if x*y*z*grid.units ≤ 2^32 then grid.wide else true
    shape grid (2^n) r = .ok (x,y,z,wide) ↔
      w ≤ grid.mx*grid.my*grid.mz*grid.units ∧ grid.supports wide = true := by
  intro w
  have size : 2 ≤ (2:Nat)^n ∧ (2:Nat)^n ≤ 2^63 :=
    ⟨Nat.pow_le_pow_right (by decide : 0 < 2) (show 1 ≤ n from positive), Nat.pow_le_pow_right (by decide) (by omega)⟩
  have work : 0 < w ∧ 2*w ≤ 2^64 := by
    unfold w NativeRawGrid.work
    cases ht : task r <;> simp <;> omega
  generalize sel : NativeRawGrid.selected RawGrid.needed w grid.units grid.mx grid.my = dims
  obtain ⟨x,y,z⟩ := dims
  unfold shape
  rw [RawGrid.gate_result work.1 u mx my mz work.2 fits x32 y32 z32 sel]
  dsimp only
  split <;> simp_all only [true_and,false_and,reduceCtorEq]
  split <;> simp_all

-- This is a sufficient numerical test, never a new Rust rejection.
def rowCheck (op : Ops) (f : GateRoundoff.Format) (l : Layout) :
    MetalNumeric.Vector → List Req → Bool
  | _, [] => true
  | v, r::rs =>
    (List.range (2^l.n)).all (fun i => [false,true].all fun im =>
      let e := selectPlane im (applyRow args r i)
      constants op e && fits f.radius (2^l.n) v e) &&
    rowCheck op f l (next v r) rs

theorem checked_rows (op : Ops) (f : GateRoundoff.Format) (l : Layout)
    (v : MetalNumeric.Vector) (rs : List Req) :
    rowCheck op f l v rs = true ↔ ready op f l v rs := by
  induction rs generalizing v with
  | nil => simp [rowCheck,ready]
  | cons r rs ih =>
    simp only [rowCheck,ready,Bool.and_eq_true,List.all_eq_true,List.mem_range,ih]
    simp [Bool.forall_bool,forall_and]

theorem checked_write (a : Arithmetic) (op : Ops) (d : Device) (b : Backend)
    (g : Source) (l : Layout) (p : Planes) (f : GateRoundoff.Format)
    (laws : Laws op f) (rate : Rate f)
    (input : (List.range (2^l.n)).all (fun i => [false,true].all fun im =>
      (decode (selectPlane im (words l p i))).isSome) = true)
    (test : rowCheck op f l (MetalNumeric.lift ∘ state l p) (requests (gateView a b g)) = true)
    (localOK : ∀ r ∈ requests (gateView a b g), physical d b g l r) :
    let q := output a op b g l p
    launch a op (deviceIssue d) b g l p = .ok q ∧ FiniteRow l q ∧
      ∀ i, i < 2^l.n → ∀ im,
        |value (selectPlane im (words l q i)) -
          component im (exactGate (gateView a b g) (state l p) i)| ≤
            cost ε (selectPlane im (((requests (gateView a b g)).foldl next
              (MetalNumeric.lift ∘ state l p)) i)) := by
  have done := (issued_iff a op d b g l p).mpr localOK
  refine ⟨done,(handoff done).2.2 f laws rate ?_ ((checked_rows ..).mp test)⟩
  intro i hi im
  have h := List.all_eq_true.mp (List.all_eq_true.mp input i (List.mem_range.mpr hi)) im
    (by cases im <;> simp)
  unfold finite value
  cases he : decode (selectPlane im (words l p i)) <;> simp_all

-- Link the checked binary64 conversion to the same stored cell consumed by
-- the action. The local cast contract says nothing about nonfinite words.
theorem stored_cell (a : Arithmetic) (castWord : Rat → Word)
    (cast : ∀ x, (decode (castWord x)).isSome = true → decode (castWord x) = some (a.cast x))
    (qs : List Nat) (nd live) (m : Payload) (wide : m.double = true)
    (ok : coefficientsOK castWord (.unitary qs nd live m) = true)
    (k : Nat) (hk : k < (2^qs.length)^2) (im : Bool) :
    decode (castWord (selectPlane im (m.atCell k))) = some (selectPlane im (m.stored a k)) := by
  have h := cast _ ((narrowed castWord qs nd live m wide).mp ok k hk im)
  cases im <;> simpa [Payload.stored,wide,narrow,selectPlane] using h

-- The independent entry checks are evaluated at their original stages;
-- this conjunction characterizes success, not error priority.
theorem entry_iff (a : Arithmetic) (op : Ops) (d : Device) (b : Backend)
    (castWord : Rat → Word) (g : Source) (l : Layout) (p : Planes) :
    (gateCheck b castWord l.n g = true ∧ capability b castWord g = true ∧
      launch a op (deviceIssue d) b g l p = .ok (output a op b g l p)) ↔
    (nonempty g = true ∧ (wires g).Nodup ∧ ∀ q ∈ wires g, q < l.n) ∧
      coefficientsOK castWord g = true ∧
      ∀ r ∈ requests (gateView a b g),
        physical d b g l r ∧ (∀ plan : Plan, plan.len = 2^l.n → operands plan 0 r) := by
  rw [← and_assoc,← Bool.and_eq_true,passes,issued_iff,← accepted, and_assoc]
  constructor
  · rintro ⟨valid,coeff,ok⟩
    exact ⟨valid,coeff,fun r mem => ⟨ok r mem,storage a b g l.n valid r mem⟩⟩
  · rintro ⟨valid,coeff,ok⟩
    exact ⟨valid,coeff,fun r mem => (ok r mem).1⟩

#print axioms acquisition_failure
#print axioms width_failure
#print axioms conversion_failure
#print axioms cuda_mask_failure
#print axioms project_launch
#print axioms project_gate
#print axioms routed
#print axioms work_order
#print axioms accepted
#print axioms narrowed
#print axioms ordered
#print axioms entry_iff
#print axioms stored_cell
#print axioms geometry
#print axioms mask_width
#print axioms checked_write
end ShotGate
