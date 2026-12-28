import CpuDenseRoundoff
import CpuOwnedUnitary
import NativeDenseCall
import HostSnapshot

namespace CpuDensePublic
open CpuDenseRoundoff CpuOwnedUnitary NativeDensityCell

abbrev Planes := List Rat × List Rat
abbrev Host := List Amplitude

abbrev split := InitialStateHandoff.split

def readAt (s : Planes) (x : Nat) : Amplitude := (s.1.getD x 0, s.2.getD x 0)

def strict (m : Nat → Amplitude) : Bool :=
  (List.range 4).all fun i => (List.range 4).all fun j =>
    i == j || m (4*i+j) == (0,0)

-- Only validated two-target payloads, classified before conversion.
structure Gate where
  a : Nat
  b : Nat
  stored64 : Bool
  coeff : Nat → Amplitude
  barrier : strict coeff = false

structure Options where
  n : Nat
  cpu : CpuRaw.Precision
  narrow : Rat → Rat
  round : Rat → Option Rat
  binade : Int
  K : Rat

def prec : CpuRaw.Precision → Precision
  | .f32 => .f32
  | .f64 => .f64

def wide : CpuRaw.Precision → Bool
  | .f32 => false
  | .f64 => true

def matrix (o : Options) (g : Gate) : Matrix :=
  let cast := if g.stored64 && !wide o.cpu then o.narrow else id
  ⟨[g.a,g.b], fun i => (cast (g.coeff i).1, cast (g.coeff i).2)⟩

def reference (o : Options) (g : Gate) (s : Planes) := applyExact (matrix o g) (readAt s)

def part (im : Bool) (z : Amplitude) := if im then z.2 else z.1

def products (m : Matrix) (s : Planes) (x : Nat) (im : Bool) :=
  exactTerms im (fun i => (m.coefficient i).1) (fun i => (m.coefficient i).2)
    (fun c => (readAt s (liftIndex m x c)).1) (fun c => (readAt s (liftIndex m x c)).2)
    (localRow m x)

theorem exact_action (o : Options) (g : Gate) (s : Planes) (x : Nat) (im : Bool) :
    ((products (matrix o g) s x im).map fun pq => pq.1 + pq.2).sum =
      part im (reference o g s x) := by
  have four : rank (matrix o g) = 4 := rfl
  unfold reference applyExact
  rw [four]
  cases im <;>
    simp [products, exactTerms, List.range_succ, sumColumns,
      ScalarAngle.phaseMul, part, Nat.mul_comm 4] <;> ring

-- The real Rust column subtracts two rounded products. The LLBC projection
-- records the sign in the second exact product. Recover its operand here.
def accumulate (r : Rat → Option Rat) (im : Bool) (acc : Rat) :
    List (Rat × Rat) → Option Rat
  | [] => some acc
  | (a,b) :: rest => do
    let term ← if im then (do let p ← r a; let q ← r b; r (p+q))
      else (do let p ← r a; let q ← r (-b); r (p-q))
    let next ← r (acc + term)
    accumulate r im next rest

theorem accumulate_eq (r : Rat → Option Rat) (odd : ∀ a, r (-a) = (r a).map Neg.neg)
    (im : Bool) (acc : Rat) (ts : List (Rat × Rat)) :
    accumulate r im acc ts = UnitaryAdmission.gramFold r acc ts := by
  induction ts generalizing acc with
  | nil => rfl
  | cons t rest ih =>
    obtain ⟨a,b⟩ := t
    rw [accumulate, UnitaryAdmission.gramFold]
    cases im
    · simp only [Bool.false_eq_true, ↓reduceIte, signed_product r odd a (-b), neg_neg,
        bind_assoc, ih]
    · simp only [↓reduceIte, bind_assoc, ih]

-- Inverse image of the store at x. The four reads are from the saved block.
def store (p : Precision) (r : Rat → Option Rat) (m : Matrix) (s : Planes)
    (a b x : Nat) (im : Bool) : Option Rat :=
  let base := replaceBits x 0 [a,b]
  let row := extractBits x [a,b]
  let idx := fun c => (sourceSlots p base a b).getD c 0
  if idx row = x then
    accumulate r im 0 (terms p im
      (fun i => (m.coefficient i).1) (fun i => (m.coefficient i).2)
      (fun c => s.1.getD (idx c) 0) (fun c => s.2.getD (idx c) 0) row)
  else none

def reached (o : Options) (g : Gate) (s : Planes) (x : Nat) (im : Bool) :=
  let (a,b,cast) := denseCall o.cpu g.stored64 g.a g.b o.narrow
  store (prec o.cpu) o.round
    ⟨[a,b], fun i => (cast (g.coeff i).1, cast (g.coeff i).2)⟩ s a b x im

def budget (o : Options) := 16 * (quantum (prec o.cpu) o.binade / 2)

structure Valid (o : Options) (g : Gate) (s : Planes) : Prop where
  distinct : g.a ≠ g.b
  left : g.a < o.n
  right : g.b < o.n
  re : s.1.length = 2^o.n
  im : s.2.length = 2^o.n
  input : ∀ x < 2^o.n, ∀ i, finite (prec o.cpu) (part i (readAt s x))
  stored : ∀ j < 16, ∀ i, finite (if g.stored64 then .f64 else .f32) (part i (g.coeff j))
  converted : ∀ j < 16, ∀ i, finite (prec o.cpu) (part i ((matrix o g).coefficient j))
  cast : g.stored64 = true → o.cpu = .f32 → ∀ j < 16, ∀ i,
    let x := part i (g.coeff j)
    ∀ z, finite .f32 z → |o.narrow x - x| ≤ |z - x|
  low : (exponentRange (prec o.cpu)).1 ≤ o.binade
  high : o.binade ≤ (exponentRange (prec o.cpu)).2
  nearest : Nearest (prec o.cpu) o.round (radius (prec o.cpu) o.binade)
  odd : ∀ a, o.round (-a) = (o.round a).map Neg.neg
  nonneg : 0 ≤ o.K
  room : 8*o.K + budget o ≤ radius (prec o.cpu) o.binade
  bounds : ∀ x < 2^o.n, ∀ im, ∀ pq ∈ products (matrix o g) s x im,
    |pq.1| ≤ o.K ∧ |pq.2| ≤ o.K

-- Every gathered column is in both planes and cannot be overwritten by
-- another active block, even if the target indices are descending.
theorem saved_columns (o : Options) (g : Gate) (s : Planes) (v : Valid o g s)
    (x : Nat) (hx : x < 2^o.n) (c : Nat) (hc : c < 4) :
    let ts := [g.a,g.b]
    let base := replaceBits x 0 ts
    let slot := (sourceSlots (prec o.cpu) base g.a g.b).getD c 0
    base < s.1.length ∧ slot < s.1.length ∧ slot < s.2.length ∧
      ∀ (other d : Nat), (∀ q ∈ ts, other.testBit q = false) → base ≠ other →
        slot ≠ replaceBits other d ts := by
  have valid : ∀ q ∈ [g.a,g.b], q < o.n := by simpa using And.intro v.left v.right
  have baseFits := GpuDensityLayout.source_replace_in_register _ _ 0 _ valid hx
  have zero := (covers_all_rows [g.a,g.b] (by simp [v.distinct]) x).1
  have ha := zero g.a (by simp)
  have hb := zero g.b (by simp)
  have fits := slot_in_register (prec o.cpu) _ _ _ _ c ha hb v.distinct v.left v.right baseFits hc
  dsimp only
  rw [v.re, v.im]
  refine ⟨baseFits, fits, fits, ?_⟩
  intro other d clear different
  have slots := UnitaryAdmission.source_two_target_slots _ _ _ c ha hb v.distinct hc
  have disjoint := independent_blocks _ _ _ c d zero clear different
  cases o.cpu
  · simpa only [prec, sourceSlots, slots.1] using disjoint
  · simpa only [prec, sourceSlots, slots.2] using disjoint

theorem component (o : Options) (g : Gate) (s : Planes) (v : Valid o g s)
    (x : Nat) (hx : x < 2^o.n) (im : Bool) :
    ∃ y, reached o g s x im = some y ∧ |y - part im (reference o g s x)| ≤ budget o := by
  have call : reached o g s x im =
      store (prec o.cpu) o.round (matrix o g) s g.a g.b x im := by
    unfold reached matrix
    cases o.cpu <;> cases g.stored64 <;> rfl
  obtain ⟨dest, y, ok, bound⟩ := certified_raw_component (prec o.cpu) o.binade v.low v.high
    o.round v.nearest im (fun i => ((matrix o g).coefficient i).1)
    (fun i => ((matrix o g).coefficient i).2) (fun i => s.1.getD i 0)
    (fun i => s.2.getD i 0) g.a g.b x v.distinct o.K v.nonneg v.room (v.bounds x hx im)
  rw [call, ← exact_action]
  exact ⟨y, by unfold store; dsimp only; simp only [dest, ↓reduceIte, accumulate_eq _ v.odd]; exact ok, bound⟩

-- Totalization is unobservable: component proves some at every used index.
def update (o : Options) (s : Planes) (g : Gate) : Planes :=
  let plane := fun im => (List.range s.1.length).map fun x => (reached o g s x im).getD 0
  (plane false, plane true)

def packed (s : Planes) := HostStateNumbers.sourceAmp s.1 s.2

def Close (o : Options) (g : Gate) (s : Planes) (host : Host) : Prop :=
  host.length = 2^o.n ∧ ∀ x < 2^o.n, ∃ z, host[x]? = some z ∧
    |z.1 - (reference o g s x).1| ≤ budget o ∧ |z.2 - (reference o g s x).2| ≤ budget o

theorem one (o : Options) (g : Gate) (s : Planes) (v : Valid o g s) :
    Close o g s (packed (update o s g)) := by
  constructor
  · simp [packed, update, HostStateNumbers.sourceAmp, v.re]
  intro x hx
  obtain ⟨r, hr, br⟩ := component o g s v x hx false
  obtain ⟨i, hi, bi⟩ := component o g s v x hx true
  refine ⟨(r,i), ?_, br, bi⟩
  simp [packed, update, HostStateNumbers.sourceAmp,
    v.re, List.getElem?_range hx, hr, hi]

-- Local bounds are on the reached input of each step. The specification
-- quantifies intermediate vectors independently of the CPU implementation.
def Safe (o : Options) : List Gate → Planes → Prop
  | [], _ => True
  | g :: gs, s => Valid o g s ∧ Safe o gs (update o s g)

def Action (o : Options) : List Gate → Planes → Host → Prop
  | [], s, host => host = s.1.zip s.2
  | g :: gs, s, host => ∃ next, Close o g s next ∧ Action o gs (split next) host

theorem action (o : Options) (gs : List Gate) (s : Planes) (safe : Safe o gs s) :
    Action o gs s (packed (gs.foldl (update o) s)) := by
  induction gs generalizing s with
  | nil => simp [Action, packed, HostStateNumbers.sourceAmp, List.zip_eq_zipWith]
  | cons g gs ih =>
    rw [Safe] at safe
    refine ⟨_, one o g s safe.1, ?_⟩
    have same : split (packed (update o s g)) = update o s g := by
      simp [InitialStateHandoff.split, packed, update, HostStateNumbers.sourceAmp]
    rw [same]
    exact ih _ safe.2

abbrev Op := NativePlan.CpuCommand Gate Unit Unit

def command (g : Gate) : Op := .barrier ⟨.otherBarrier, [g]⟩

def policy (g : Gate) := NativeCpuOwnedUnitary.ownerRoute (strict g.coeff) 2

def emit (o : Options) (invalid : E) (block : PlanModel.Block Gate) : Except E (List Op) :=
  NativePlan.cpuBlock (wide o.cpu) (fun _ => []) (fun _ => .error invalid)
    (fun _ _ => .error ()) invalid invalid block

theorem lowered (o : Options) (invalid : E) (gs : List Gate) (acc : List Op) :
    (Refinement.collect policy gs).foldlM (NativePlan.cpuAppend (emit o invalid)) acc =
      .ok (acc ++ gs.map command) := by
  induction gs generalizing acc with
  | nil => simp [Refinement.collect]; rfl
  | cons g gs ih =>
    have next : NativePlan.next policy g gs = (⟨.otherBarrier, [g]⟩, gs) := by
      simp [NativePlan.next, policy, NativeCpuOwnedUnitary.ownerRoute, g.barrier, PlanModel.contract]
    rw [Refinement.collect, next]
    change (Refinement.collect policy gs).foldlM _ (acc ++ [command g]) = _
    rw [ih]
    simp

def callback (o : Options) (invalid : E) (s : Planes) : Op → Except E Planes
  | .barrier ⟨.otherBarrier, [g]⟩ =>
    match CpuRaw.sourceLeaf o.cpu .barrier with
    | .gate => .ok (update o s g)
    | _ => .error invalid
  | _ => .error invalid

theorem traversed (o : Options) (invalid : E) (gs : List Gate) (s : Planes) :
    CircuitOrderSpec.executeChecked (callback o invalid)
      (NativeCpuOwnedUnitary.gateWalk (gs.map command)) s = .ok (gs.foldl (update o) s) := by
  rw [source_visits_forward]
  induction gs generalizing s with
  | nil => rfl
  | cons g gs ih =>
    have step : callback o invalid s (command g) = .ok (update o s g) := by
      simp [callback, command, CpuRaw.cpu_raw_lowered, CpuRaw.expectedLeaf]
    simp only [CircuitOrderSpec.executeChecked, List.map_cons, List.foldlM_cons, step,
      List.foldl_cons, Except.bind, Bind.bind]
    exact ih _

-- Reached effects for this request, in their native and public error domains.
-- A successful allocation or box has no authority to replace any values.
structure Effects (E F : Type) where
  python : Except F Unit
  normRound : Rat → Rat
  splitReserved : Bool
  inputError : InitialStateHandoff.Outcome → E
  admit : HostSnapshot.Stage → Except E Unit
  snapshot : Except E Unit
  planning : Except E Unit
  reserveOps : Nat → Except E Unit
  storage : Except E Unit
  estimate : Except E Unit
  resource : Except E Unit
  width : Except E Unit
  allocate : Bool → Nat → Except E Unit
  host : Nat → Except E Unit
  translate : E → F
  box : Except F Unit
  wrap : Except F Unit
  invalid : E

variable {E F : Type}

def inputPrecision : CpuRaw.Precision → InitialStateHandoff.Precision
  | .f32 => .f32
  | .f64 => .f64

open InitialStateHandoff in
def prepare (o : Options) (xs : Host) (e : Effects E F) : Except E Planes :=
  let p := inputPrecision o.cpu
  (prepared e.normRound p p (2^o.n) (xs.map some) e.splitReserved).mapError e.inputError

open InitialStateHandoff in
def inputStatus (o : Options) (xs : Host) (e : Effects E F) : Except E Unit :=
  match validateInput e.normRound (inputPrecision o.cpu) (2^o.n) (xs.map some) with
  | .accepted => if e.splitReserved then .ok () else .error (e.inputError .resource)
  | fault => .error (e.inputError fault)

open InitialStateHandoff in
theorem same_input (o : Options) (xs : Host) (e : Effects E F) :
    prepare o xs e = (inputStatus o xs e).map (fun _ => split xs) := by
  have decoded : (xs.map some).mapM id = some xs := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp [List.mapM_cons, ih]
  unfold prepare inputStatus prepared
  cases hv : validateInput e.normRound (inputPrecision o.cpu) (2^o.n) (xs.map some) <;>
    cases e.splitReserved <;> simp [hv, decoded, Except.map, Except.mapError]

def build (o : Options) (gs : List Gate) (e : Effects E F) : Except E (List Op) := do
  e.snapshot
  let original ← HostSnapshot.snapshot (fun g => Except.ok g) gs
  e.planning
  let blocks := Refinement.collect policy original
  NativePlan.cpuPublish
    (NativePlan.cpuLower (some blocks.length) e.invalid e.reserveOps (emit o e.invalid) blocks)
    (fun _ => e.storage)

def buildStatus (gs : List Gate) (e : Effects E F) : Except E Unit := do
  e.snapshot
  e.planning
  e.reserveOps gs.length
  e.storage

theorem built (o : Options) (gs : List Gate) (e : Effects E F) :
    build o gs e = (buildStatus gs e).map (fun _ => gs.map command) := by
  have copy : HostSnapshot.snapshot (fun g => Except.ok g : Gate → Except E Gate) gs = .ok gs := by
    rw [HostSnapshot.source_snapshot_order, HostSnapshot.copies_preserve_order _ id gs
      (by intro g _; rfl)]
    simp
  have count : (Refinement.collect policy gs).length = gs.length := by
    clear copy
    induction gs with
    | nil => simp [Refinement.collect]
    | cons g gs ih =>
      rw [Refinement.collect]
      simp [NativePlan.next, policy, NativeCpuOwnedUnitary.ownerRoute, g.barrier,
        PlanModel.contract, ih]
  unfold build buildStatus
  rw [copy]
  simp only [NativePlan.cpuPublish, NativePlan.cpuLower, Bind.bind, Except.bind, count, lowered, List.nil_append]
  cases e.snapshot <;> first | rfl | cases e.planning <;> first | rfl |
    cases e.reserveOps gs.length <;> rfl

def execute (o : Options) (e : Effects E F) (ops : List Op) (s : Planes) : Except E Planes := do
  e.estimate
  let check : CpuRaw.Stage → Except E Unit := fun
    | .resource => e.resource
    | .width => e.width
    | .input => (HostSnapshot.reservePlanes (wide o.cpu)
        (fun im => if im then s.2.length else s.1.length) e.allocate).map (fun _ => ())
  CpuRaw.sourceRun .sequential check
    (fun | .invocation => HostSnapshot.sourceOwnedPlanes (wide o.cpu) s | .zero => ([], []))
    (fun _ => o.cpu)
    (fun p payload state => match payload with
      | .planned => CircuitOrderSpec.executeChecked (callback {o with cpu := p} e.invalid)
          (NativeCpuOwnedUnitary.gateWalk ops) state
      | _ => .error e.invalid) e.invalid

def executionStatus (e : Effects E F) (s : Planes) : Except E Unit := do
  e.estimate
  e.resource
  e.width
  e.allocate false s.1.length
  e.allocate true s.2.length

theorem executed (o : Options) (e : Effects E F) (gs : List Gate) (s : Planes) :
    execute o e (gs.map command) s =
      (executionStatus e s).map (fun _ => gs.foldl (update o) s) := by
  unfold execute
  simp only [CpuRaw.cpu_raw_refines, CpuRaw.run, CpuRaw.contractRoute, CpuRaw.preflight,
    HostSnapshot.reservePlanes, HostSnapshot.sourceCopyOrder, HostSnapshot.sourceOwnedPlanes,
    Bool.false_eq_true, ↓reduceIte, ite_self, HostSnapshot.copies, traversed]
  unfold executionStatus
  cases e.estimate <;> first | rfl | cases e.resource <;> first | rfl | cases e.width <;>
    first | rfl | cases e.allocate false s.1.length <;>
      first | rfl | cases e.allocate true s.2.length <;> rfl

def bytes (o : Options) := if wide o.cpu then 16 else 8

-- The cache slot belongs to this immutable circuit. All key fields except
-- precision are fixed by fused CPU statevector execution without readback.
def run (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F) :
    Except F Host := do
  e.python
  let key := wide o.cpu
  let slot := if hit then some (key, gs.map command) else none
  let input := prepare o xs e
  let raw := RawPublication.sourcePublish input (fun s =>
    (HostSnapshot.invoke e.admit slot key (fun _ => build o gs e) s (execute o e)).2)
    e.host (bytes o) e.translate
  HostStateNumbers.sourceReturnedNative (fun state => e.box.map fun _ => state) (fun _ => e.wrap) raw

-- Independent first refusal. No amplitude, gate implementation or output
-- oracle occurs in this ordering contract.
def first (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F) :
    Except F Unit := do
  e.python
  let native : Except E Unit := do
    inputStatus o xs e
    HostSnapshot.admission [.circuit, .width, .input, .capability, .extra] e.admit
    if !hit then buildStatus gs e
    executionStatus e (split xs)
    e.host (xs.length * bytes o)
  native.mapError e.translate
  e.box
  e.wrap

def beforeHost (gs : List Gate) (s : Planes) (hit : Bool) (e : Effects E F) : Except E Unit := do
  HostSnapshot.admission [.circuit, .width, .input, .capability, .extra] e.admit
  if !hit then buildStatus gs e
  executionStatus e s

theorem invoked (o : Options) (gs : List Gate) (s : Planes) (hit : Bool) (e : Effects E F) :
    let key := wide o.cpu
    let slot := if hit then some (key, gs.map command) else none
    (HostSnapshot.invoke e.admit slot key (fun _ => build o gs e) s (execute o e)).2 =
      (beforeHost gs s hit e).map (fun _ => gs.foldl (update o) s) := by
  dsimp only
  unfold HostSnapshot.invoke beforeHost
  rw [← show HostSnapshot.sourceAdmission = [.circuit,.width,.input,.capability,.extra] from rfl]
  rw [built]
  cases a : HostSnapshot.admission HostSnapshot.sourceAdmission e.admit with
  | error err => rfl
  | ok u =>
    cases hit <;> cases h : buildStatus gs e <;>
      simp [HostSnapshot.cached, executed, Bind.bind, Except.bind, Except.map]

theorem outputLength (o : Options) (gs : List Gate) (s : Planes) :
    (gs.foldl (update o) s).1.length = s.1.length := by
  induction gs generalizing s with
  | nil => rfl
  | cons g gs ih => rw [List.foldl_cons, ih]; simp [update]

theorem result (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F) :
    run o gs xs hit e =
      (first o gs xs hit e).map (fun _ => packed (gs.foldl (update o) (split xs))) := by
  have order : first o gs xs hit e = (do
      e.python
      ((do inputStatus o xs e; beforeHost gs (split xs) hit e; e.host (xs.length * bytes o) :
        Except E Unit).mapError e.translate)
      e.box
      e.wrap) := by
    cases hit <;> simp [first, beforeHost, bind_assoc]
  rw [order]
  unfold run
  simp only [same_input]
  cases e.python with
  | error _ => rfl
  | ok _ =>
    cases inputStatus o xs e with
    | error _ => rfl
    | ok _ =>
      simp only [Bind.bind, Except.bind, Except.map, RawPublication.sourcePublish,
        HostStateNumbers.sourceReturnedNative, invoked]
      cases h : beforeHost gs (split xs) hit e with
      | error _ => rfl
      | ok _ =>
        have len := outputLength o gs (split xs)
        obtain ⟨re, im, heq⟩ : ∃ re im, gs.foldl (update o) (split xs) = (re, im) := ⟨_, _, rfl⟩
        rw [heq] at len ⊢
        simp [InitialStateHandoff.split] at len
        simp only [len, packed]
        cases e.host (xs.length * bytes o) <;> first | rfl | cases e.box <;>
          rfl

theorem public_action (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F)
    (safe : Safe o gs (split xs)) (ok : first o gs xs hit e = .ok ()) :
    ∃ host, run o gs xs hit e = .ok host ∧ Action o gs (split xs) host := by
  rw [result, ok]
  exact ⟨_, rfl, action o gs _ safe⟩

theorem first_refusal (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F)
    (err : F) (bad : first o gs xs hit e = .error err) :
    run o gs xs hit e = .error err ∧ RawPublication.successAt (run o gs xs hit e, 0) = none := by
  rw [result, bad]
  exact ⟨rfl, rfl⟩

end CpuDensePublic
