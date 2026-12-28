namespace CpuPayload
open CpuReturnReentry CpuContinuation AcceptedBranches PreparedHandoff PreparedHandoffSource
open PreparedOwnership

structure Request where
  circuit : Nat
  width : Nat
  precision : Precision
  planes : Planes
  fusion : Bool := true

structure Plan (q : Request) where
  token : Nat
  host : Nat

abbrev Payload (S A : Type) := Owner Nat S A

structure Stages (C S A : Type) where
  newNoReadback : (q : Request) → Except C (Plan q)
  account : {q : Request} → Plan q → Except C A
  execute : {q : Request} → Plan q → Except C S


def Stages.run (ops : Stages C S A) (q : Request) (make : Nat → S → A → T) :=
  (ops.newNoReadback q).bind fun plan =>
  (ops.account plan).bind fun accounting =>
  (ops.execute plan).map fun state => make plan.host state accounting

structure Calls (E C N S A : Type) extends Stages C S A where
  generation : Nat
  py : C → N
  requestError : Failure E → N
  translate : N → E
  box : Payload S A → Except N Nat
  wrap : Nat → Except E Unit

variable {E C N S A : Type} (k : Calls E C N S A)

def build (q : Request) : Except C (Payload S A) :=
  k.toStages.run q (issue k.generation .cpu)

theorem stages (ops : Stages C S A) (q : Request) (make : Nat → S → A → T) :
    ops.run q make = match ops.newNoReadback q with
      | .error e => .error e
      | .ok plan => match ops.account plan with
        | .error e => .error e
        | .ok a => match ops.execute plan with
          | .error e => .error e
          | .ok state => .ok (make plan.host state a) := by
  unfold Stages.run
  cases ops.newNoReadback q with
  | error => rfl
  | ok plan =>
    cases ops.account plan <;> cases ops.execute plan <;> rfl

def reject : Failure E → E
  | .original e => e
  | other => k.translate (k.requestError other)

-- Capture the native member of this construction at the same commit point as the slot.
def register (key : Nat) (before : Nat → Option P) (raw : Except E (Except C P))
    (py : C → N) (box : P → Except N Nat) (translate : N → E) (wrap : Nat → Except E Unit) :=
  let native := raw.map fun built => nativeReturn built py box
  let setup := installMiss {} key (.ok ()) fun _ =>
    native.bind fun result => do
      let handle ← result.2.mapError translate
      wrap handle
      pure (sourceWrapperMember handle)
  let owners := match setup.slot.handle with
    | none => before
    | some t => fun h => if h = t then native.toOption.bind Prod.fst else before h
  (setup, owners)

def fresh (key circuit width : Nat) (p : Precision) (input : Except (Failure E) Planes) :=
  register key (fun _ => none)
    ((input.mapError (reject k)).map fun planes => build k ⟨circuit,width,p,planes,true⟩)
    k.py k.box k.translate k.wrap

def failed (key : Nat) (e : E) : Setup E := ⟨{}, [.prepare key], .error e⟩

theorem inputFailure (key circuit width : Nat) (p : Precision) (e : Failure E) :
    (fresh k key circuit width p (.error e)).1 = failed key (reject k e) := by rfl

theorem laterFailures (key circuit width : Nat) (p : Precision) (x : Planes)
    (c : C) (v : Payload S A) (n : N) (t : Nat) (e : E) :
    let raw := build k ⟨circuit,width,p,x,true⟩
    let s := (fresh k key circuit width p (.ok x)).1
    (raw = .error c → s = failed key (k.translate (k.py c))) ∧
    (raw = .ok v → k.box v = .error n → s = failed key (k.translate n)) ∧
    (raw = .ok v → k.box v = .ok t → k.wrap t = .error e → s = failed key e) := by
  intro raw s
  refine ⟨?_, ?_, ?_⟩ <;> intros <;>
    simp_all [s, fresh, register, raw, Except.mapError, Except.map, nativeReturn,
      HostStateNumbers.sourcePyO3Return, sourceNativeMember, Except.bind, Bind.bind] <;> rfl

-- Nonempty General Pauli route. Stop at the CPU borrow, before reduction.
structure Gates (E A T : Type) where
  parse : Except E T
  validate : Nat → T → Except E Unit
  preflight : A → T → Except E Unit

-- Only the native member of this installed slot is visible. Handles are
-- opaque and may be recycled after detachment.
def borrow (s : Setup E × (Nat → Option (Payload S A))) (g : Gates E A T) :
    Option (Except E (S × T)) :=
  (s.1.slot.handle.bind s.2).bind fun o =>
    o.host.bind fun h =>
    match o.backing with
    | some (.cpu,state) => some (g.parse.bind fun ts =>
        (g.validate h ts).bind fun _ => (g.preflight o.accounting ts).map fun _ => (state,ts))
    | _ => none

theorem noBorrow (owners : Nat → Option (Payload S A)) (key : Nat) (e : E) (g : Gates E A T) :
    borrow (failed key e, owners) g = none := by rfl

#print axioms noBorrow

theorem sameCall (rn : Rat → Rat) (r : Ports E) (bits n key circuit : Nat)
    (p : Precision) (c : Check E) (raw : Rows) (v : AcceptedBranches.Vector p) (previous : Rows)
    (checked : checkedReturn p (producer rn bits n p c) raw = .ok (erase v))
    (argument : previous = widenRows p (erase v))
    (hc : r.conversion = .ok n) (hb : r.backend = .ok ()) (hi : r.copy = .ok ())
    (ha : allocate r (prec p) bits (2^n) = .ok ())
    (plan : Plan ⟨circuit,n,p,((erase v).map Prod.fst,(erase v).map Prod.snd),true⟩)
    (a : A) (state : S) (t : Nat)
    (hp : k.newNoReadback _ = .ok plan) (hac : k.account plan = .ok a)
    (he : k.execute plan = .ok state)
    (boxed : k.box (issue k.generation .cpu plan.host state a) = .ok t)
    (wrapped : k.wrap t = .ok ())
    (g : Gates E A T) :
    let s := fresh k key circuit n p (AcceptedBranches.prepare rn r bits p previous)
    s.1 = ⟨⟨some key,some t⟩,[.prepare key],.ok t⟩ ∧
    s.1.slot.handle.bind s.2 = some (issue k.generation .cpu plan.host state a) ∧
    borrow s g = some (g.parse.bind fun ts =>
      (g.validate plan.host ts).bind fun _ => (g.preflight a ts).map fun _ => (state,ts)) := by
  have input := reentry rn r bits n p c raw v previous checked argument
  simp only [branches,hc,hb,hi,ite_true,ha,Except.map] at input
  have built : build k ⟨circuit,n,p,((erase v).map Prod.fst,(erase v).map Prod.snd),true⟩ =
      .ok (issue k.generation .cpu plan.host state a) := by
    unfold build Stages.run
    rw [hp]
    simp only [Except.bind,hac,he,Except.map]
  intro s
  have commit : s.1 = ⟨⟨some key,some t⟩,[.prepare key],.ok t⟩ := by
    unfold s fresh register
    rw [input]
    simp only [Except.mapError, Except.bind, built, installMiss,
      Bind.bind, nativeReturn, HostStateNumbers.sourcePyO3Return, sourceNativeMember, Except.map,
      boxed, wrapped]
    rfl
  have registered : s.1.slot.handle.bind s.2 =
      some (issue k.generation .cpu plan.host state a) := by
    unfold s fresh register
    rw [input]
    simp [Except.mapError, Except.bind, built, installMiss, Bind.bind, nativeReturn,
      HostStateNumbers.sourcePyO3Return, sourceNativeMember, Except.map, boxed, wrapped,
      Pure.pure, Except.pure, sourceWrapperMember, acquire, sourceHit, detach, sourceDetach,
      Except.toOption]
  refine ⟨commit, registered, ?_⟩
  simp [borrow, registered, issue, stored]
#print axioms stages
#print axioms inputFailure
#print axioms laterFailures
#print axioms sameCall
end CpuPayload
