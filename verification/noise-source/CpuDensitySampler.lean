import ActualSampler
import Control
import DensitySampler
import GpuDensityExecution

namespace CpuDensitySampler
open DensityFactory
open Noise.simulator.density
open GpuDensityExecution (place placedSpec)
variable {G K R E X P M : Type}

abbrev App K := Placement K
abbrev Event G K := G ⊕ App K
abbrev Matrix R := Kraus.Mat Nat R
abbrev Planes := InitialPlanes Rat Rat

-- One group at each retained boundary, including the terminal boundary.
-- Difference lists preserve left-to-right order, including coincident hits.
abbrev Build G K := List (Event G K) → List (Event G K)
def emitGate (g : Nat → G) (b : Nat) (s : Build G K) : Build G K :=
  fun tail => s (.inl (g b) :: tail)
def emitApp (s : Build G K) (a : App K) : Build G K :=
  fun tail => s (.inr a :: tail)

structure Circuit (G : Type) where
  qubits : Nat
  count : Nat
  gate : Nat → G

abbrev Native G K := NativeRequest (Circuit G) Planes K Unit

def events (c : Circuit G) (groups : List (List (App K))) :=
  placedSpec (emitGate c.gate) emitApp groups 0 id []

def scan (q : Native G K) : List (Event G K) :=
  GpuDensityExecution.visit (emitGate q.circuit.gate) emitApp
    (List.replicate (q.circuit.count+1) []) 0 (q.applications.map fun a => (a.1,a)) id []

theorem scanned (q : Native G K) (groups : List (List (App K)))
    (size : groups.length = q.circuit.count+1)
    (queue : q.applications.map (fun a => (a.1,a)) = place 0 groups) :
    scan q = events q.circuit groups := by
  have shape (xs : List (List (App K))) (b : Nat) (queueRows : List (Nat × App K)) (s : Build G K) :
      GpuDensityExecution.visit (emitGate q.circuit.gate) emitApp
        (List.replicate xs.length []) b queueRows s =
      GpuDensityExecution.visit (emitGate q.circuit.gate) emitApp xs b queueRows s := by
    induction xs generalizing b queueRows s with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.length_cons, List.replicate_succ, GpuDensityExecution.visit, ih]
      cases xs <;> simp
  rw [scan, queue, ← size, shape, GpuDensityExecution.placement_refines]
  rfl

-- Finite decoded coordinates. Descriptors provide the embedded operators in
-- the supplied target order. Residuals are local, before buffer selection.
structure Cpu (G K R E : Type) where
  star : R → R
  pair : Rat → Rat → R
  real : R → Option Rat
  unitary : Precision → G → Matrix R
  kraus : Precision → List Nat → K → List (Matrix R)
  validate : Native G K → Except E Unit
  support : Native G K → Except E Unit
  resources : Native G K → Except E Unit
  initErr : Precision → Planes → Matrix R
  check : Precision → Matrix R → Event G K → Except E Unit
  residual : Precision → Matrix R → Event G K → Matrix R
  dead : Matrix R → E → Matrix R
  trace : List (Option Rat) → Option Rat
  traceError : E
  reserve : Nat → Except E Unit
  invalid : E
  tail : Except E Unit

-- run_cpu repeats native validation before CPU support and resource checks.
def Cpu.setup (cpu : Cpu G K R E) (q : Native G K) : Except E Unit := do
  cpu.validate q
  cpu.support q
  cpu.resources q

variable [CommSemiring R]

def vector (cpu : Cpu G K R E) : Planes → Nat → R
  | .zero => fun i => if i = 0 then 1 else 0
  | .basis j => fun i => if i = j then 1 else 0
  | .f32 re im | .f64 re im => fun i => cpu.pair (re[i]?.getD 0) (im[i]?.getD 0)

def start (cpu : Cpu G K R E) (q : Native G K) : Matrix R :=
  let outer := Kraus.outer cpu.star (vector cpu q.state)
  match q.state with
  | .zero | .basis _ => outer
  | _ => fun i j => outer i j + cpu.initErr q.precision q.state i j

def destination (cpu : Cpu G K R E) (p : Precision) (d : Nat) (m : Matrix R)
    (x : Event G K) : Matrix R :=
  let ks := match x with
    | .inl g => [cpu.unitary p g]
    | .inr (_,qs,k) => cpu.kraus p qs k
  fun i j => Kraus.channel (List.range d) cpu.star ks m i j + cpu.residual p m x i j

abbrev Select R := Precision → Matrix R → Matrix R → Matrix R
def commit : Select R := fun _ _ next => next

def callback (select : Select R) (cpu : Cpu G K R E) (p : Precision) (d : Nat)
    (m : Matrix R) (item : Scheduled G (App K)) : Aeneas.Std.core.result.Result Unit E × Matrix R :=
  let x := match item with | .Gate g => Sum.inl g | .Channel a => Sum.inr a
  match cpu.check p m x with
  | .error e => (.Err e, cpu.dead m e)
  | .ok () =>
    let next := destination cpu p d m x
    (.Ok (), match item with | .Gate _ => next | .Channel _ => select p m next)

omit [CommSemiring R] in
theorem current : (ActualSampler.commit : Select R) = commit := by
  funext p m next
  cases p <;> rfl

def execute (select : Select R) (cpu : Cpu G K R E) (q : Native G K)
    (xs : List (Event G K)) : Except E (Matrix R) := do
  cpu.setup q
  match Schedule.visit (callback select cpu q.precision (2^q.circuit.qubits)) (start cpu q) xs with
  | (.Ok (), m) => return m
  | (.Err e, _) => .error e

def diagonal (cpu : Cpu G K R E) (d : Nat) (m : Matrix R) :=
  (List.range d).map fun i =>
    let k := ActualSampler.offset d i
    cpu.real (m (k / d) (k % d))

omit [CommSemiring R] in
theorem basis_order (cpu : Cpu G K R E) (d : Nat) (m : Matrix R) :
    diagonal cpu d m = (List.range d).map (fun i => cpu.real (m i i)) := by
  apply List.map_congr_left
  intro i hi
  obtain ⟨row,col⟩ := GpuDensityExecution.row_major i i d (List.mem_range.mp hi)
  simp only [ActualSampler.offset, row, col]

def cell (p : Precision) (bad : E) (x : Option Rat) : Except E Rat := do
  let some v := x | .error bad
  let tol : Rat := match p with | .f32 => 32 / 2^23 | .f64 => 64 / 2^52
  if v < -tol then .error bad else return max v 0

theorem first_cell (p : Precision) (bad e : E) (xs : List (Option Rat))
    (failed : xs.mapM (cell p bad) = .error e) :
    ∃ front x rest values, xs = front ++ x :: rest ∧
      front.mapM (cell p bad) = .ok values ∧ cell p bad x = .error e := by
  induction xs with
  | nil => cases failed
  | cons x xs ih =>
    cases step : cell p bad x with
    | error reason =>
      simp [List.mapM_cons, step, Bind.bind, Except.bind] at failed
      exact ⟨[],x,xs,[],rfl,rfl,by rw [step, failed]⟩
    | ok value =>
      cases tail : xs.mapM (cell p bad) with
      | ok => simp [List.mapM_cons, step, tail, Bind.bind, Except.bind, Pure.pure, Except.pure] at failed
      | error reason =>
        simp [List.mapM_cons, step, tail, Bind.bind, Except.bind] at failed
        subst reason
        obtain ⟨front,y,rest,values,eq,prior,h⟩ := ih tail
        exact ⟨x::front,y,rest,value::values,by simp [eq],by
          simp [List.mapM_cons, step, prior, Bind.bind, Except.bind, Pure.pure, Except.pure],h⟩

def reduceDiagonal (cpu : Cpu G K R E) (q : Native G K) (raw : List (Option Rat)) :
    Except E Frame := do
  let d := 2^q.circuit.qubits
  let some t := cpu.trace raw | .error cpu.traceError
  cpu.reserve d
  let ps ← raw.mapM (cell q.precision cpu.invalid)
  cpu.tail
  return ⟨some ps, [], t⟩

def finish (cpu : Cpu G K R E) (q : Native G K) (m : Matrix R) :=
  reduceDiagonal cpu q (diagonal cpu (2^q.circuit.qubits) m)

-- A successful visit commits the left fold of *all* local actions. In
-- particular a success flag alone cannot authorize reading a stale matrix.
theorem committed (cpu : Cpu G K R E) (p : Precision) (d : Nat) (xs : List (Event G K))
    (s m : Matrix R)
    (ok : Schedule.visit (callback commit cpu p d) s xs = (.Ok (),m)) :
    m = xs.foldl (destination cpu p d) s := by
  induction xs generalizing s with
  | nil => exact (congrArg Prod.snd ok).symm
  | cons x xs ih =>
    rw [List.foldl_cons]
    apply ih
    cases x with
    | inl g =>
      cases h : cpu.check p s (.inl g) <;>
        simp [Schedule.visit, Schedule.event, callback, h] at ok
      exact ok
    | inr a =>
      cases h : cpu.check p s (.inr a) <;>
        simp [Schedule.visit, Schedule.event, callback, commit, h] at ok
      exact ok

def result (cpu : Cpu G K R E) (q : Native G K) (xs : List (Event G K)) :=
  match execute commit cpu q xs with
  | .error e => Except.error e
  | .ok _ =>
    let d := 2^q.circuit.qubits
    let m := xs.foldl (destination cpu q.precision d) (start cpu q)
    reduceDiagonal cpu q ((List.range d).map fun i => cpu.real (m i i))

theorem read_current (cpu : Cpu G K R E) (q : Native G K) (xs : List (Event G K)) :
    (execute commit cpu q xs).bind (finish cpu q) = result cpu q xs := by
  unfold result execute
  cases setup : cpu.setup q with
  | error => rfl
  | ok u =>
    cases u
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure]
    rcases hv : Schedule.visit (callback commit cpu q.precision (2^q.circuit.qubits))
      (start cpu q) xs with ⟨ret,m⟩
    cases ret with
    | Err => rfl
    | Ok u =>
      cases u
      simp only [finish, basis_order, committed _ _ _ _ _ _ hv]

section Scheduler
open Aeneas Aeneas.Std

-- Recover both native slices from the independent grouped order.
theorem operands (g : Nat → G) (groups : List (List (App K))) (b : Nat) :
    Schedule.lower b (placedSpec (emitGate g) emitApp groups b id []) =
      ((List.range' b (groups.length-1)).map g, place b groups) := by
  have appendApps (xs : List (App K)) (s : Build G K) :
      xs.foldl emitApp s = fun t => s (xs.map Sum.inr ++ t) := by
    induction xs generalizing s with
    | nil => rfl
    | cons x xs ih => rw [List.foldl_cons, ih]; rfl
  have build (gs : List (List (App K))) (k : Nat) (s : Build G K) :
      placedSpec (emitGate g) emitApp gs k s [] =
        s (placedSpec (emitGate g) emitApp gs k id []) := by
    induction gs generalizing k s with
    | nil => rfl
    | cons xs rest ih =>
      simp only [placedSpec, appendApps]
      split
      · rfl
      · rw [ih, ih (k+1) (emitGate g k (fun t => id (xs.map Sum.inr ++ t)))]
        rfl
  induction groups generalizing b with
  | nil => rfl
  | cons xs rest ih =>
    rw [placedSpec, appendApps]
    cases rest with
    | nil =>
      simpa [place, Schedule.lower] using Schedule.prepend_channels b xs ([] : List (Event G K))
    | cons ys tail =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
      rw [build]
      simp [emitGate, Schedule.prepend_channels, Schedule.lower, ih, place, List.range'_succ]

theorem replay (q : Native G K) (groups : List (List (App K)))
    (size : groups.length = q.circuit.count+1)
    (queue : q.applications.map (fun a => (a.1,a)) = place 0 groups)
    (cpu : Cpu G K R E) {B : Type}
    (read : core.ops.function.Fn B (App K) Usize)
    (call : core.ops.function.FnMut (Matrix R) (Scheduled G (App K)) (core.result.Result Unit E))
    (k : App K → Usize) (b : B) (bound : ∀ a, read.call b a = .ok (k a))
    (leaf : ∀ s x, call.call_mut s x =
      .ok (callback ActualSampler.commit cpu q.precision (2^q.circuit.qubits) s x))
    (gates : Slice G) (apps : Slice (App K))
    (hg : gates.val = (List.range' 0 q.circuit.count).map q.circuit.gate)
    (ha : apps.val = q.applications) (indices : ∀ a ∈ apps.val, (k a).val = a.1) :
    try_schedule read call gates apps b (start cpu q) ⦃ out =>
      out = Schedule.visit (callback commit cpu q.precision (2^q.circuit.qubits))
        (start cpu q) (events q.circuit groups) ⦄ := by
  rw [current] at leaf
  apply Schedule.replayLower read call k b bound _ leaf
  · simp [events, operands, size, hg]
  · rw [events, operands, ← queue, ← ha]
    exact List.map_congr_left fun a h => by rw [indices a h]
end Scheduler

structure Host (E : Type) where
  shape : E
  negative : E
  mass : E
  sum64 : List Rat → Option Rat
  round64 : Rat → Rat
  draw : List Rat → Nat → Except E (List Nat)

-- Successful bridge conversion is a floating vector. Nonfinite cells already
-- failed in cell. sum64 and the two equal isclose tolerances use float64.
def denominator (h : Host E) (c : Circuit G) (p : Precision) (xs : List Rat) :
    Except E Rat := do
  if xs.length != 2^c.qubits then .error h.shape
  if xs.any (· < 0) then .error h.negative
  let some t := h.sum64 xs | .error h.mass
  let tol := h.round64 (ActualSampler.tolerance p)
  if |h.round64 (t-1)| ≤ h.round64 (tol+tol) then return t else .error h.mass

def divided (h : Host E) (xs : List Rat) (t : Rat) :=
  (TerminalPayload.normalize xs t).map h.round64

def normalize (h : Host E) (c : Circuit G) (p : Precision) (xs : List Rat) :=
  (denominator h c p xs).map (divided h xs)

variable {N : Type}
abbrev Hooks G X P M K E N R := Leaves (Circuit G) X P M Planes K Unit E N (Matrix R)
abbrev Req G X P := Request (Circuit G) X P Unit

def attach (h : Hooks G X P M K E N R) (cpu : Cpu G K R N) (host : Host E) :=
  { h with cpu := fun q => execute ActualSampler.commit cpu q (scan q)
           finish := finish cpu, normalize := normalize host, draw := host.draw }

def prepared (r : Req G X P) (s : Planes) (apps : List (App K)) (limit : Option Nat) :
    Native G K := ⟨r.circuit,r.precision,s,apps,true,[],limit⟩

def Admitted (r : Req G X P) (h : Hooks G X P M K E N R) (s : Planes)
    (apps : List (App K)) (limit : Option Nat) :=
  r.device = .cpu ∧ (r.mode = .standard ∨ r.mode = .ideal) ∧
  h.quota r = .ok () ∧
  ∃ (lookup : P → M) (owners : List (List Nat × K)),
    let rows := materialized r.placements lookup
    h.materialize r = .ok lookup ∧
    h.prepare r (initial r.input) rows = .ok (s,limit) ∧
    rows.mapM (fun row => (h.copy row.2.2).map (row.2.1, ·)) = .ok owners ∧
    rows.mapM (fun (b,qs,k) => (h.copy k).map (b,qs, ·)) = .ok apps ∧
    h.validate (native r s apps limit) = .ok ()

-- Draw errors may have consumed random words. Only the success arm exposes rows.
def Keys (mode : Mode) (host : Host E) (shots : Nat) (ps : List Rat)
    (out : Except E Public) : Prop :=
  match mode with
  | .estimate => False
  | .ideal => ∃ rows, out = .ok (.ideal rows) ∧ rows.Pairwise (fun a b => a.1 < b.1) ∧
      ∀ k w, (k,w) ∈ rows ↔ ∃ v, ps[k]? = some v ∧ v * (shots : Rat) = w ∧ 0 < w
  | .standard =>
    match host.draw ps shots with
    | .error e => out = .error e
    | .ok ns => ∃ rows, out = .ok (.standard rows) ∧ rows.Pairwise (fun a b => a.1 < b.1) ∧
      (rows.map Prod.snd).sum = shots ∧ ∀ k n, (k,n) ∈ rows ↔
        k < ps.length ∧ ns[k]? = some n ∧ 0 < n

def Outcome (r : Req G X P) (shots : Nat) (host : Host E) (translate : N → E)
    (missing : E) (nativeResult : Except N Frame) (out : Except E Public) : Prop :=
  match nativeResult with
  | .error e => out = .error (translate e)
  | .ok f => match f.probabilities with
    | none => out = .error missing
    | some xs => match denominator host r.circuit r.precision xs with
      | .error e => out = .error e
      | .ok t => Keys r.mode host shots (divided host xs t) out

def DrawOK (host : Host E) (shots : Nat) (reached : Except E (List Rat)) :=
  ∀ ps ns, reached = .ok ps → host.draw ps shots = .ok ns →
    ns.length = ps.length ∧ ns.sum = shots

-- No assumption on the draw, including its success or its state after an
-- error, is needed on a failing preparation/native/validation prefix.
def beforeDraw (r : Req G X P) (host : Host E) (translate : N → E) (missing : E)
    (res : Except N Frame) : Except E (List Rat) := do
  let f ← res.mapError translate
  let some xs := f.probabilities | .error missing
  normalize host r.circuit r.precision xs

theorem rejected (r : Req G X P) (shots : Nat) (host : Host E) (translate : N → E)
    (missing : E) (weighted : Terms Unit → Rat → List Rat → Except E GpuDensityObservable.C)
    (res : Except N Frame) (mode : r.mode = .standard ∨ r.mode = .ideal)
    (e : E) (bad : beforeDraw r host translate missing res = .error e) :
    (match res with
      | .error reason => Except.error (translate reason)
      | .ok f => deliver r shots f missing (normalize host) weighted host.draw) = .error e := by
  cases res with
  | error => simpa [beforeDraw, Except.mapError, Bind.bind, Except.bind] using bad
  | ok f =>
    simp only [beforeDraw, Except.mapError, Bind.bind, Except.bind] at bad
    cases diag : f.probabilities with
    | none =>
      dsimp only
      rw [missing_diagonal_stops _ _ _ _ _ _ _ diag mode]
      simpa [diag] using bad
    | some xs =>
      exact no_sample_after_failed_probability _ _ _ xs _ _ _ _ _ diag
        (by simpa [diag] using bad) mode

omit [CommSemiring R] in
theorem first_finish (cpu : Cpu G K R E) (q : Native G K) (m : Matrix R) (e : E)
    (failed : finish cpu q m = .error e) :
    let d := 2^q.circuit.qubits
    let raw := (List.range d).map fun i => cpu.real (m i i)
    match cpu.trace raw with
    | none => e = cpu.traceError
    | some _ => match cpu.reserve d with
      | .error err => e = err
      | .ok () => match raw.mapM (cell q.precision cpu.invalid) with
        | .error err => e = err
        | .ok _ => cpu.tail = .error e := by
  simp only [finish, reduceDiagonal, basis_order, Bind.bind, Except.bind, Pure.pure, Except.pure] at failed
  dsimp only
  split <;> simp_all
  split <;> simp_all
  split <;> simp_all
  cases h : cpu.tail <;> simp_all

theorem terminal (r : Req G X P) (shots : Nat) (host : Host E) (translate : N → E)
    (missing : E) (weighted : Terms Unit → Rat → List Rat → Except E GpuDensityObservable.C)
    (res : Except N Frame) (mode : r.mode = .standard ∨ r.mode = .ideal)
    (positive : 0 < shots)
    (drawOK : r.mode = .standard → DrawOK host shots (beforeDraw r host translate missing res)) :
    Outcome r shots host translate missing res (match (generalizing := false) res with
      | .error e => .error (translate e)
      | .ok f => deliver r shots f missing (normalize host) weighted host.draw) := by
  cases res with
  | error => rfl
  | ok f =>
    cases diag : f.probabilities with
    | none =>
      simp only [Outcome, diag]
      exact missing_diagonal_stops _ _ _ _ _ _ _ diag mode
    | some xs =>
      simp only [Outcome, diag]
      cases total : denominator host r.circuit r.precision xs with
      | error e =>
        exact no_sample_after_failed_probability _ _ _ xs _ _ _ _ _ diag
          (by simp [normalize, total, Except.map]) mode
      | ok t =>
        let ps := divided host xs t
        have norm : normalize host r.circuit r.precision xs = .ok ps := by
          simp [normalize, total, Except.map, ps]
        have chosen := chosen_public_consumers (E := E) r shots f xs ps
        rcases mode with h | h
        · simp only [Keys, h]
          cases draw : host.draw (divided host xs t) shots with
          | error e =>
            simp [deliver, h, diag, norm, Bind.bind, Except.bind, ps, draw]
          | ok ns =>
            obtain ⟨shape,mass⟩ := drawOK h ps ns
              (by simp [beforeDraw, Except.mapError, Bind.bind, Except.bind, diag, norm]) draw
            obtain ⟨rows,eq,sorted,count,keys⟩ :=
              TerminalPayload.standard_public ps (fun _ => ns) shots shape mass
            have same := Except.ok.inj eq
            exact ⟨rows, (chosen ns (0,0) missing (normalize host) weighted host.draw).2.2
              h diag norm draw |>.trans (by rw [← same]), sorted, count, keys⟩
        · simp only [Keys,h]
          obtain ⟨rows,eq,sorted,keys⟩ := TerminalPayload.ideal_public ps 1 shots positive
          have one : TerminalPayload.normalize ps 1 = ps := by simp [TerminalPayload.normalize]
          rw [one] at eq
          have same := Except.ok.inj eq
          refine ⟨rows, (chosen [] (0,0) missing (normalize host) weighted host.draw).2.1
            h diag norm |>.trans (by rw [← same]), sorted, ?_⟩
          simpa using keys

def inputPlanes (r : Req G Planes P) : Planes := (initial r.input).getD .zero

def InputOK (r : Req G Planes P) : Prop :=
  match r.input, r.precision with
  | .circuit, _ | .circuitState, _ => True
  | .vector (.f32 re im), .f32 | .vector (.f64 re im), .f64 =>
    re.length = 2^r.circuit.qubits ∧ im.length = 2^r.circuit.qubits
  | _, _ => False

theorem public_sampler (r : Req G Planes P) (shots : Nat) (positive : 0 < shots)
    (h : Hooks G Planes P M K E N R) (cpu : Cpu G K R N) (host : Host E)
    (apps : List (App K)) (limit : Option Nat) (groups : List (List (App K)))
    (_input : InputOK r) (admit : Admitted r h (inputPlanes r) apps limit)
    (size : groups.length = r.circuit.count+1)
    (queue : apps.map (fun a => (a.1,a)) = place 0 groups)
    (drawOK : r.mode = .standard → DrawOK host shots
      (beforeDraw r host h.publicError h.missing
        (result cpu (prepared r (inputPlanes r) apps limit) (events r.circuit groups)))) :
    let q := prepared r (inputPlanes r) apps limit
    Outcome r shots host h.publicError h.missing
      (result cpu q (events r.circuit groups))
      (run r shots (attach h cpu host)) := by
  obtain ⟨device, mode, quota, lookup, owners, material, prep, copies, ordered, valid⟩ := admit
  dsimp only
  rw [← read_current] at drawOK ⊢
  rw [same_call r shots (attach h cpu host) (inputPlanes r) lookup owners apps limit
    (.inl positive) quota material prep copies ordered valid]
  let q := prepared r (inputPlanes r) apps limit
  have order := scanned q groups size queue
  have result := terminal r shots host h.publicError h.missing h.weighted
    ((execute commit cpu q (events r.circuit groups)).bind (finish cpu q)) mode positive drawOK
  rcases mode with m | m <;>
    simp only [device, m, attach, current, q, prepared] at order ⊢ <;>
    rw [order] <;> exact result

theorem first_callback (cpu : Cpu G K R E) (q : Native G K) (xs : List (Event G K))
    (e : E) (failed : execute commit cpu q xs = .error e) :
    cpu.setup q = .error e ∨
      (cpu.setup q = .ok () ∧ ∃ after, CpuTrajectorySchedule.StopsAt
        (callback commit cpu q.precision (2^q.circuit.qubits)) (start cpu q) after e xs) := by
  cases setup : cpu.setup q with
  | error err =>
    simp [execute, setup, Bind.bind, Except.bind] at failed
    exact .inl (by rw [failed])
  | ok u =>
    cases u
    right
    refine ⟨rfl, ?_⟩
    rcases hv : Schedule.visit
      (callback commit cpu q.precision (2^q.circuit.qubits)) (start cpu q) xs with ⟨ret,m⟩
    cases ret with
    | Ok u => cases u; simp [execute, setup, hv, Bind.bind, Except.bind, Pure.pure, Except.pure] at failed
    | Err err =>
      simp [execute, setup, hv, Bind.bind, Except.bind] at failed
      subst err
      exact ⟨m, CpuTrajectorySchedule.visit_error _ _ _ _ _ hv⟩

-- Instantiate the existing error budget with the exact divisor and rounded
-- vector of this call, keeping accumulation and division errors separate.
theorem normalized (host : Host E) (c : Circuit G) (p : Precision) (xs : List Rat)
    (t : Rat) (accepted : denominator host c p xs = .ok t)
    (target : Fin xs.length → Rat) (nonnegative : ∀ i, 0 ≤ target i)
    (unit : ∑ i, target i = 1) (positive : 0 < t) :
    ∃ ps, normalize host c p xs = .ok ps ∧
      let x := fun i : Fin xs.length => xs.get i
      let y := fun i : Fin xs.length => (ps[i.val]?).getD 0
      t * (∑ i, |y i - target i|) ≤ (∑ i, |t * y i - x i|) +
        2 * (∑ i, |x i - target i|) + |t - ∑ i, x i| := by
  refine ⟨divided host xs t, by simp [normalize, accepted, Except.map], ?_⟩
  exact NoiseDensitySampler.normalized_l1 Finset.univ target target _ _ (M := 1)
    (fun i _ => nonnegative i) unit (fun _ _ => by simp) positive le_rfl le_rfl le_rfl

namespace Example
-- Real one-qubit restriction. X and the sole nonzero BitFlip(1) branch
-- are permutations. The deterministic draw is a point-mass witness only.
def flip : Matrix Nat := fun i j => if i+j = 1 then 1 else 0

def cpu : Cpu Unit Unit Nat Unit where
  star := id
  pair := fun _ _ => 0
  real := fun x => some x
  unitary := fun _ _ => flip
  kraus := fun _ _ _ => [flip]
  validate := fun _ => .ok ()
  support := fun _ => .ok ()
  resources := fun _ => .ok ()
  initErr := fun _ _ _ _ => 0
  check := fun _ _ _ => .ok ()
  residual := fun _ _ _ _ _ => 0
  dead := fun m _ => m
  trace := fun xs => some ((xs.map (fun x => x.getD 0)).sum)
  traceError := ()
  reserve := fun _ => .ok ()
  invalid := ()
  tail := .ok ()

def host : Host Unit where
  shape := ()
  negative := ()
  mass := ()
  sum64 := fun xs => some xs.sum
  round64 := id
  draw := fun ps n => .ok (ps.map fun x => if x = 1 then n else 0)

def hooks : Hooks Unit Planes Unit Unit Unit Unit Unit Nat where
  quota := fun _ => .ok ()
  materialize := fun _ => .ok id
  prepare := fun _ _ _ => .ok (.zero,none)
  copy := Except.ok
  validate := fun _ => .ok ()
  cpu := fun _ => .error ()
  metal := fun _ => .error ()
  cuda := fun _ => .error ()
  finish := fun _ _ => .error ()
  publicError := id
  missing := ()
  normalize := fun _ _ _ => .error ()
  weighted := fun _ _ _ => .error ()
  draw := fun _ _ => .error ()

def request (p : Precision) (mode : Mode) : Req Unit Planes Unit :=
  ⟨⟨1,1,fun _ => ()⟩,.cpu,p,.circuit,[(1,[0],())],[],none,mode⟩

def totals (p : Precision) : Option (Rat × Rat) :=
  let r := request p .ideal
  let q := prepared r .zero r.placements none
  match (execute ActualSampler.commit cpu q (scan q)).bind (finish cpu q) with
  | .ok ⟨some xs,_,t⟩ => some (t,xs.sum)
  | _ => none

-- Even the stale projection preserves these two scalars.
theorem conserved : totals .f32 = some (1,1) ∧ totals .f64 = some (1,1) := by decide +kernel

def returned (p : Precision) :=
  let call := fun mode => run (request p mode) 4 (attach hooks cpu host)
  match call .ideal, call .standard with
  | .ok (.ideal weights), .ok (.standard counts) => (weights,counts)
  | _, _ => ([],[])

#eval returned .f32
#eval returned .f64
theorem returned_key32 : returned .f32 = ([(0,4)],[(0,4)]) := by decide +kernel
theorem returned_key64 : returned .f64 = ([(0,4)],[(0,4)]) := by decide +kernel
end Example

#print axioms public_sampler
#print axioms first_callback
#print axioms read_current
#print axioms first_cell
#print axioms first_finish
#print axioms rejected
#print axioms Example.conserved
#print axioms Example.returned_key32
#print axioms Example.returned_key64
#print axioms replay
#print axioms normalized
#print axioms basis_order
end CpuDensitySampler
