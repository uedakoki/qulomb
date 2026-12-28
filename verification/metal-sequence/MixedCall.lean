import MeasureOrder

namespace MixedCall
open GateCache.BuilderLifecycle GateCache.NativeBuilderLifecycle
open GpuShotDescriptor ActualShotDescriptors

inductive Failure where
  | native (e : NativeCall.Error)
  | shape | duplicate | target (q : Nat) | classical (c : Nat) | width

-- PyO3 has produced two ordered usize vectors. Prefixes are used for
-- membership only; each check precedes the next pair, then the width check.
def pairs (n bits : Nat) (seenQ seenC : List Nat) :
    List Nat → List Nat → Except Failure Unit
  | [], [] => .ok ()
  | q :: qs, c :: cs =>
    if q ∈ seenQ ∨ c ∈ seenC then .error .duplicate
    else if q ≥ n then .error (.target q)
    else if c ≥ bits then .error (.classical c)
    else pairs n bits (q :: seenQ) (c :: seenC) qs cs
  | _, _ => .error .shape

def measure (n bits : Nat) (d : Descriptor) : Except Failure Unit :=
  if d.1 = [] ∨ d.1.length ≠ d.2.length then .error .shape else
  let size : Except Failure Unit := if d.1.length ≥ 64 then .error .width else .ok ()
  let scan := pairs n bits [] [] d.1 d.2
  if widthFirst then size.bind fun _ => scan else scan.bind fun _ => size

theorem pair_before_width (n bits : Nat) (d : Descriptor) (e : Failure)
    (wide : 64 ≤ d.1.length) (same : d.1.length = d.2.length)
    (bad : pairs n bits [] [] d.1 d.2 = .error e) :
    measure n bits d = .error e := by
  have live : d.1 ≠ [] := by intro h; simp [h] at wide
  simp [measure,live,same,widthFirst,bad,Except.bind]

private theorem bounds (n bits : Nat) (a b qs cs : List Nat)
    (ok : pairs n bits a b qs cs = .ok ()) :
    (∀ q ∈ qs, q < n) ∧ (∀ c ∈ cs, c < bits) := by
  induction qs generalizing a b cs with
  | nil => cases cs <;> simp_all [pairs]
  | cons q qs ih =>
    cases cs with
    | nil => contradiction
    | cons c cs =>
      rw [pairs] at ok
      split at ok
      · contradiction
      split at ok
      · contradiction
      split at ok
      · contradiction
      obtain ⟨hq,hc⟩ := ih _ _ _ ok
      simp only [List.forall_mem_cons]
      exact ⟨⟨by omega,hq⟩,⟨by omega,hc⟩⟩

abbrev Op := Sum NativeCall.Item Descriptor
abbrev Entry := Template Op (Nat × MetalAction.Sites)

def liftEntry : NativeCall.Entry → Entry
  | .fixed g => .fixed (.inl g)
  | .rotation k d i => .rotation k d i

def make (k : Rotation) (d : Nat × MetalAction.Sites) (v : Option Rat) : Op :=
  .inl (NativeCall.make k d v)

def descriptor : Op → Option Descriptor
  | .inl _ => none
  | .inr d => some d

def event : Entry → Option Descriptor
  | .fixed g => descriptor g
  | .rotation .. => none

structure Host where
  base : NativeCall.Host
  bits : Nat
  prepare : List Op → Except Failure Unit
  copyVector : List Nat → Except Failure Unit

def validate (h : Host) : Op → Except Failure Unit
  | .inl g => (NativeCall.validate h.base.n g).mapError Failure.native
  | .inr d => measure h.base.n h.bits d

def effectsAt (h : Host) (stage : NativeCall.Stage) : AppendEffects Op Failure :=
  let p := NativeCall.effectsAt h.base stage
  ⟨validate h,p.maxSize,p.gateBytes,.native p.lengthError,.native p.storageError,
    fun k bytes => (p.reserve k bytes).mapError Failure.native⟩

def effects (h : Host) := effectsAt h .binding

-- append_concrete indexes all operations, not a filtered gate list.
def appendConcrete (h : Host) (pos : Nat) (source : List Op) (i : Nat) : Except Failure Entry := do
  let some g := source[i]? | throw (.native .index)
  admit (effectsAt h (.registration pos)) g []
  return .fixed g

-- An ordinary parameter method or an indexed copy from a mixed snapshot.
abbrev Method := Sum NativeCall.ParamMethod (List Op × Nat)

def register (h : Host) (count : Nat) (entry : Method × Nat) : Except Failure Entry :=
  match entry.1 with
  | .inl method => ((NativeCall.register h.base count (method,entry.2)).mapError Failure.native).map liftEntry
  | .inr (source,i) => appendConcrete h entry.2 source i

def copyCheck (h : Host) (op : Op) : Except Failure Unit := do
  match op with
  | .inl x =>
    let g ← x.mapError Failure.native
    (h.base.copy g).mapError Failure.native
  | .inr d =>
    h.copyVector d.1
    h.copyVector d.2

def copy (h : Host) (op : Op) := (copyCheck h op).map fun _ => op

def materialize (vs : List (Option Rat)) (xs : List Entry) :=
  xs.map (instantiate make (NativeCall.readSlot vs))

def run (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry) :=
  ((NativeCall.inputs count vs).mapError Failure.native).bind fun _ =>
    (bindLoop (effects h) make (NativeCall.readSlot vs) [] xs).bind (build h.prepare (copy h))

def rebind (h : Host) (count : Nat) (vs : List (Option Rat)) (methods : List Method) :=
  (methods.zipIdx.mapM (register h count)).bind (run h count vs)

theorem registration_first (h : Host) (count : Nat) (vs : List (Option Rat))
    (front tail : List Method) (bad : Method) (e : Failure) (done : List Entry)
    (prior : front.zipIdx.mapM (register h count) = .ok done)
    (failed : register h count (bad,front.length) = .error e) :
    rebind h count vs (front ++ bad :: tail) = .error e := by
  unfold rebind
  rw [List.zipIdx_append,List.zipIdx_cons,Nat.zero_add,List.mapM_append,List.mapM_cons,prior,failed]
  rfl

theorem ordered (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry) :
    run h count vs xs = ((NativeCall.inputs count vs).mapError Failure.native).bind fun _ =>
      (checkAll (effects h) [] (materialize vs xs)).bind fun _ =>
        build h.prepare (copy h) (materialize vs xs) := by
  simp only [run,rebound,List.nil_append,materialize]

theorem first_measurement_error (h : Host) (count : Nat) (vs : List (Option Rat))
    (front tail : List Entry) (d : Descriptor) (e : Failure)
    (vector : NativeCall.inputs count vs = .ok ())
    (prior : checkAll (effects h) [] (materialize vs front) = .ok ())
    (bad : measure h.base.n h.bits d = .error e) :
    run h count vs (front ++ .fixed (.inr d) :: tail) = .error e := by
  have walk (live pre : List Op) (pass : checkAll (effects h) live pre = .ok ()) :
      checkAll (effects h) live (pre ++ .inr d :: materialize vs tail) = .error e := by
    induction pre generalizing live with
    | nil => simp [checkAll,admit,effects,effectsAt,validate,bad,Except.bind]
    | cons x rest ih =>
      simp only [List.cons_append,checkAll] at pass ⊢
      cases a : admit (effects h) x live <;> simp [a,Except.bind] at pass ⊢
      exact ih _ pass
  rw [ordered,vector,materialize,List.map_append,List.map_cons]
  have failed := walk [] _ prior
  simp only [materialize] at failed
  rw [instantiate,failed]
  rfl

private theorem copied (h : Host) (xs ys : List Op)
    (ok : HostSnapshot.copies (copy h) xs = .ok ys) : ys = xs := by
  induction xs generalizing ys with
  | nil => simpa [HostSnapshot.copies] using ok.symm
  | cons x xs ih =>
    have fixed (y : Op) (eq : copy h x = .ok y) : y = x := by
      cases c : copyCheck h x <;> simp [copy,c,Except.map] at eq
      exact eq.symm
    rw [HostSnapshot.copies] at ok
    cases c : copy h x with
    | error => rw [c] at ok; contradiction
    | ok y =>
      cases t : HostSnapshot.copies (copy h) xs with
      | error => simp [c,t] at ok
      | ok zs => simpa [c,t,fixed y c,ih zs t] using ok.symm

private theorem valid (h : Host) (live xs : List Op)
    (ok : checkAll (effects h) live xs = .ok ()) : ∀ g ∈ xs, validate h g = .ok () := by
  induction xs generalizing live with
  | nil => simp
  | cons g gs ih =>
    rw [checkAll] at ok
    cases a : admit (effects h) g live with
    | error => rw [a] at ok; contradiction
    | ok =>
      rw [a] at ok
      simp only [List.forall_mem_cons]
      refine ⟨?_,ih _ ok⟩
      cases v : validate h g with
      | ok => rfl
      | error => simp [admit,effects,effectsAt,v,Except.bind] at a

theorem snapshot (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry)
    (ys : List Op) (ok : run h count vs xs = .ok ys) :
    vs.length = count ∧ ys = materialize vs xs ∧ ys.length = xs.length ∧
    ys.map descriptor = xs.map event ∧ ∀ g ∈ ys, validate h g = .ok () := by
  rw [ordered] at ok
  cases v : NativeCall.inputs count vs with
  | error => rw [v] at ok; contradiction
  | ok =>
    have len : vs.length = count := by
      by_contra bad
      unfold NativeCall.inputs at v
      rw [ite_eq_left bad] at v
      contradiction
    rw [v] at ok
    change ((checkAll (effects h) [] (materialize vs xs)).bind _) = _ at ok
    cases c : checkAll (effects h) [] (materialize vs xs) with
    | error => rw [c] at ok; contradiction
    | ok =>
      rw [c] at ok
      change build h.prepare (copy h) (materialize vs xs) = .ok ys at ok
      unfold build at ok
      rw [GateCache.HostSnapshot.source_snapshot_order] at ok
      cases p : h.prepare (materialize vs xs) <;> rw [p] at ok
      · contradiction
      have same := copied h (materialize vs xs) ys ok
      subst ys
      refine ⟨len,rfl,List.length_map _,?_,valid h [] _ c⟩
      rw [materialize,List.map_map]
      apply List.map_congr_left
      intro x _
      cases x <;> rfl

-- Gate positions count measurements too. The slot still indexes the current
-- parameter vector, never the instruction position or measurement ordinal.
theorem bound_gate (h : Host) (count : Nat) (vs : List (Option Rat))
    (front tail : List Entry) (g : NativeCall.Entry) (ys : List Op)
    (ok : run h count vs (front ++ liftEntry g :: tail) = .ok ys) :
    ys[front.length]? =
      some (.inl (instantiate NativeCall.make (NativeCall.readSlot vs) g)) := by
  rw [(snapshot h count vs _ ys ok).2.1,materialize,List.getElem?_map]
  cases g <;> simp [liftEntry,instantiate,make]

-- Only the admitted descriptor is sent to the existing measurement protocol.
-- A host cbit may exceed u32, so the device conversion guard is separate.
theorem occurrence (h : Host) (count : Nat) (vs : List (Option Rat))
    (front tail : List Entry) (d : Descriptor) (ys : List Op)
    (ok : run h count vs (front ++ .fixed (.inr d) :: tail) = .ok ys)
    (width : h.base.n < 64) (cbits : ∀ c ∈ d.2, c < 2^32) :
    let ordinal := ((front.map event).filterMap id).length
    GpuMixedReplay.Accepted d ∧ (∀ c ∈ d.2, c < h.bits) ∧
    (prepare metalTargetOrder (ys.map descriptor))[ordinal]? = some d ∧
    (prepare cudaTargetOrder (ys.map descriptor))[ordinal]? = some d := by
  obtain ⟨_,same,_,order,allValid⟩ := snapshot h count vs _ ys ok
  have checked : measure h.base.n h.bits d = .ok () :=
    allValid (.inr d) (by rw [same]; simp [materialize,instantiate])
  simp only [measure,widthFirst,Bool.false_eq_true,↓reduceIte] at checked
  split at checked
  · contradiction
  rename_i shape
  cases p : pairs h.base.n h.bits [] [] d.1 d.2 with
  | error => rw [p] at checked; contradiction
  | ok =>
    rw [p] at checked
    have small : d.1.length < 64 := by
      by_contra! ge
      simp [Except.bind,ge] at checked
    obtain ⟨targets,cls⟩ := bounds _ _ _ _ _ _ p
    have fit : Fits d := ⟨fun q mem => by have := targets q mem; omega,cbits⟩
    refine ⟨⟨fit,small,(not_not.mp (not_or.mp shape).2).symm⟩,cls,?_⟩
    rw [order,List.map_append,List.map_cons]
    exact reached_descriptor _ _ _ fit

-- A selected fixed measurement retains its source descriptor at the
-- original instruction position even when surrounding slots are rebound.
theorem selected (h : Host) (count : Nat) (vs : List (Option Rat))
    (front tail : List Method) (source : List Op) (index : Nat) (d : Descriptor)
    (atSource : source[index]? = some (.inr d)) (ys : List Op)
    (ok : rebind h count vs (front ++ .inr (source,index) :: tail) = .ok ys) :
    ys[front.length]? = some (.inr d) := by
  have length (ms : List (Method × Nat)) (es : List Entry)
      (built : ms.mapM (register h count) = .ok es) : es.length = ms.length := by
    induction ms generalizing es with
    | nil => cases built; rfl
    | cons x xs ih =>
      rw [List.mapM_cons] at built
      cases r : register h count x <;> rw [r] at built
      · contradiction
      cases rest : xs.mapM (register h count) <;> rw [rest] at built
      · contradiction
      cases built
      simp [ih _ rest]
  unfold rebind at ok
  rw [List.zipIdx_append,List.zipIdx_cons,Nat.zero_add,List.mapM_append,List.mapM_cons] at ok
  cases f : front.zipIdx.mapM (register h count) <;> rw [f] at ok
  · contradiction
  rename_i before
  cases r : register h count (.inr (source,index),front.length) <;> rw [r] at ok
  · contradiction
  rename_i x
  have fixed : x = .fixed (.inr d) := by
    change appendConcrete h front.length source index = .ok x at r
    unfold appendConcrete at r
    rw [atSource] at r
    cases a : admit (effectsAt h (.registration front.length)) (.inr d) [] <;>
      simp [a,bind,Except.bind,pure,Except.pure] at r
    exact r.symm
  subst x
  cases t : (tail.zipIdx (front.length + 1)).mapM (register h count) <;> rw [t] at ok
  · contradiction
  rename_i after
  have same := (snapshot h count vs (before ++ .fixed (.inr d) :: after) ys ok).2.1
  rw [same,materialize,List.getElem?_map,← List.length_zipIdx (i := 0) (l := front),← length _ _ f]
  simp [instantiate]

#print axioms registration_first
#print axioms first_measurement_error
#print axioms selected
#print axioms bound_gate
#print axioms pair_before_width
#print axioms ordered
#print axioms snapshot
#print axioms occurrence
end MixedCall
