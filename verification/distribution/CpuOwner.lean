import Registered

namespace DistributionCpuOwner
open CpuPayload PreparedHandoff PreparedHandoffSource PreparedCallTrace ObservableRoutes
open RetainedCpuPauli (Planes nativeReply retained_hit_exact)
open PreparedAccounting (Counters)
variable {E C N : Type}

-- CPU execution returns stored planes, not scores or a selected cache entry.
abbrev Runtime (E C N : Type) := Calls E C N Planes Counters

def access (reg : Nat → Option (CpuPayload.Payload Planes Counters)) (t : Nat) :=
  (reg t).bind fun value => value.backing.map Prod.snd

def Hit (key width : Nat) (s : Setup E × (Nat → Option (CpuPayload.Payload Planes Counters)))
    (t : Nat) (x : Planes) (c : Counters) : Prop :=
  let stored := fun h => (access s.2 h).getD ⟨.f32,[],[]⟩
  let account := fun h => PreparedAccounting.Owner.mk true true
    (((s.2 h).map (·.accounting)).getD ⟨0,0⟩)
  s.1.slot = ⟨some key,some t⟩ ∧ stored t = x ∧ (account t).counters = c ∧
  ∀ (rows : List (PauliReduction.Word × WeightedReduction.C)) (limit : Nat) (bad : E)
    (cleanup wrap : Except E Unit),
    let op := converted rows
    let call := fun native => invoke limit false bad (.ok ()) s.1.slot key (.error bad) (.error bad)
      account stored native op.weights bad cleanup wrap
    (x.re.length = 2^width → x.im.length = 2^width →
      call (nativeReply (.ok ()) (.ok ()) op.route) =
        ⟨s.1.slot,[],wrap.map fun _ => WeightedReduction.reference
          ((rows.map Prod.fst).map fun w =>
            (PauliReduction.term x.amplitude (List.range (2^width)) w,0)) (rows.map Prod.snd)⟩) ∧
    ∀ e, call (nativeReply (.error e) (.ok ()) op.route) = ⟨{},[.close t],.error e⟩

private theorem hit (key width t g host : Nat) (x : Planes) (c : Counters)
    (s : Setup E × (Nat → Option (CpuPayload.Payload Planes Counters)))
    (slot : s.1.slot = ⟨some key,some t⟩) (reg : s.2 t = some (issue g .cpu host x c)) :
    Hit key width s t x c := by
  unfold Hit
  intro stored account
  have same : stored t = x := by simp [stored,access,reg,issue,PreparedHandoffSource.stored]
  refine ⟨slot,same,?_,?_⟩
  · simp [account,reg,issue,PreparedHandoffSource.stored]
  intro rows limit bad cleanup wrap op call
  unfold call
  rw [slot]
  constructor
  · intro re im
    rw [retained_hit_exact limit key t (2^width) bad bad (.error bad) (.error bad)
      account stored x x re im same rfl op.route op.weights op.shape cleanup wrap]
    simp only [op,converted,words_preserved]
  · intro e
    rw [selected_failure limit key t op _ (.error bad) (.error bad) account stored
      _ e bad cleanup wrap (by simp [PreparedOwnership.sourceHit]) (.inl rfl),
      PreparedOwnership.same_identity_reuses]
    rfl

-- Derive the backing and accounting from the plan that was actually built.
-- The public installation has no handle on any earlier error.
theorem fresh_call {G Circuit : Type} (k : Runtime E C N) (key circuit bits : Nat)
    (p : CpuReturnReentry.Precision) (rn : Rat → Rat) (ports : AcceptedBranches.Ports E)
    (adapter : PublicReentry.Adapter G Circuit E) (n : Nat) (check : CpuContinuation.Check E)
    (gates : List G) (initial : CpuContinuation.Rows) :
    let returned := PublicReentry.evaluate adapter n p (AcceptedBranches.producer rn bits n p check)
      gates initial true
    let width := ports.conversion.toOption.getD 0
    let attempt := returned.map fun xs =>
      fresh k key circuit width p (AcceptedBranches.prepare rn ports bits p xs)
    match returned with
    | .error e => attempt = .error e
    | .ok previous =>
      let input := AcceptedBranches.prepare rn ports bits p previous
      let s := fresh k key circuit width p input
      attempt = .ok s ∧
      match input with
      | .error e => s.1 = failed key (reject k e) ∧ s.2 = fun _ => none
      | .ok planes =>
        let q : Request := ⟨circuit,width,p,planes,true⟩
        let fail := fun e => s.1 = failed key e ∧ s.2 = fun _ => none
        match k.newNoReadback q with
        | .error e => fail (k.translate (k.py e))
        | .ok plan => match k.account plan with
          | .error e => fail (k.translate (k.py e))
          | .ok c => match k.execute plan with
            | .error e => fail (k.translate (k.py e))
            | .ok x =>
              let payload := issue k.generation .cpu plan.host x c
              match k.box payload with
              | .error e => fail (k.translate e)
              | .ok t => match k.wrap t with
                | .error e => fail e
                | .ok () => s.1.result = .ok t ∧ s.2 t = some payload ∧ Hit key width s t x c := by
  intro returned width attempt
  unfold attempt
  cases returned with
  | error => rfl
  | ok previous =>
    refine ⟨rfl,?_⟩
    cases AcceptedBranches.prepare rn ports bits p previous with
    | error => exact ⟨rfl,rfl⟩
    | ok planes =>
      let q : Request := ⟨circuit,width,p,planes,true⟩
      simp only [fresh,register,Except.mapError,Except.map,build,stages]
      cases hp : k.newNoReadback q with
      | error => exact ⟨rfl,rfl⟩
      | ok plan =>
        dsimp only
        cases hc : k.account plan with
        | error => exact ⟨rfl,rfl⟩
        | ok c =>
          dsimp only
          cases hx : k.execute plan with
          | error => exact ⟨rfl,rfl⟩
          | ok x =>
            simp only [nativeReturn,HostStateNumbers.sourcePyO3Return,sourceNativeMember,
              Except.map,Except.mapError,Bind.bind,Except.bind]
            cases hb : k.box (issue k.generation .cpu plan.host x c) with
            | error => exact ⟨rfl,rfl⟩
            | ok t =>
              dsimp only
              cases hw : k.wrap t with
              | error => exact ⟨rfl,rfl⟩
              | ok =>
                refine ⟨rfl,?_,hit key width t k.generation plan.host x c _ rfl ?_⟩ <;>
                  simp [installMiss,PreparedOwnership.acquire,PreparedOwnership.sourceHit,
                    sourceWrapperMember,PreparedOwnership.detach,PreparedOwnership.sourceDetach,Except.toOption,Except.bind,Pure.pure,Except.pure]

-- After operator conversion and index validation, an empty sum detaches
-- before the unprepared Z path converts the circuit. No simulator is built.
def empty (slot : PreparedOwnership.Slot) (reg : Registry) (sync : Barrier) (runtime : Nat)
    (convert : Except Failure Nat) (wrap : WeightedReduction.C → Except Failure Unit) :=
  let release := match slot.handle with
    | none => some (Except.ok () : Reply)
    | some _ => (observe .zero slot reg sync runtime).map Observation.answer
  let value := WeightedReduction.run WeightedReduction.sourceOperation [] []
  (PreparedOwnership.detach slot |>.1, release.bind fun reply => value.map fun v => do
    reply
    let _ ← convert
    wrap v
    return v)

theorem uncached (reg : Registry) (sync : Barrier) (runtime : Nat)
    (convert : Except Failure Nat) (wrap : WeightedReduction.C → Except Failure Unit) :
    empty {} reg sync runtime convert wrap = ({},some (match convert with
      | .error e => Except.error e
      | .ok _ => (wrap (0,0)).map fun _ => ((0,0) : WeightedReduction.C))) := by
  cases convert with
  | error => rfl
  | ok =>
    change (_,some ((wrap (0,0)).bind fun _ => .ok (0,0))) = _
    cases wrap (0,0) <;> rfl

theorem empty_call (key t g host : Nat) (b : Buffers) (c : Counters) (route : PreparedHandoffSource.Route)
    (reg : Registry) (sync : Barrier) (runtime : Nat)
    (convert : Except Failure Nat) (wrap : WeightedReduction.C → Except Failure Unit)
    (live : reg t = some (issue g (selected route) host b c)) :
    let answer := match convert with
      | .error e => Except.error e
      | .ok _ => (wrap (0,0)).map fun _ => ((0,0) : WeightedReduction.C)
    empty ⟨some key,some t⟩ reg sync runtime convert wrap =
      ({},some (match (required route t g host b c sync runtime).reply with
        | .error e => Except.error e
        | .ok () => answer)) := by
  intro answer
  unfold empty
  rw [public_release .zero key t g host route b c reg sync runtime live]
  simp only [contract,Option.map,Option.bind,WeightedReduction.source_matches [] [] rfl]
  cases (required route t g host b c sync runtime).reply <;> cases hc : convert <;>
    simp only [answer,hc,Bind.bind,Except.bind] <;> try rfl
  all_goals cases wrap (0,0) <;> rfl

#print axioms uncached
#print axioms empty_call
#print axioms fresh_call
end DistributionCpuOwner
