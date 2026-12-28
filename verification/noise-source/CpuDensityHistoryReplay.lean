import Control
import CpuDensityHistory

namespace CpuDensityHistory
open Aeneas Aeneas.Std Noise.simulator.density

def payload (gate : G → Matrix n) (channel : C → Channel) : G ⊕ C → Matrix n ⊕ Channel
  | .inl g => .inl (gate g)
  | .inr ch => .inr (channel ch)

def decodedStep (gate : G → Matrix n) (channel : C → Channel) (s : Schedule.GateStep G C) :
    Schedule.GateStep (Matrix n) Channel :=
  ⟨s.depth.map channel, s.retained.map gate, s.gateNoise.map channel, s.intervals.map channel⟩

theorem decoded_source (gate : G → Matrix n) (channel : C → Channel)
    (tail : List C) (ss : List (Schedule.GateStep G C)) :
    (Schedule.source tail ss).map (payload gate channel) =
      Schedule.source (tail.map channel) (ss.map (decodedStep gate channel)) := by
  induction ss with
  | nil => simp [Schedule.source, payload, List.map_map, Function.comp_def]
  | cons front rest ih =>
    cases front with
    | mk depth retained gateNoise intervals =>
      cases retained <;> simp [Schedule.source, decodedStep, List.map_map, Function.comp_def, payload, ih]

-- The represented probability tree is for this one accepted schedule, not
-- a free list of histories. The gate/operator inputs are decoded at the
-- stored coefficient seam; the reached callback premises below are local.
def actualSteps (gate : G → Matrix n) (channel : C → Channel)
    (tail : List C) (ss : List (Schedule.GateStep G C)) :=
  (Schedule.source tail ss).map (fun e => operators (payload gate channel e))

theorem actualSteps_decoded (gate : G → Matrix n) (channel : C → Channel)
    (tail : List C) (ss : List (Schedule.GateStep G C)) :
    actualSteps gate channel tail ss = steps (tail.map channel) (ss.map (decodedStep gate channel)) := by
  simp only [actualSteps, steps, ← decoded_source gate channel tail ss, List.map_map, Function.comp_def]

theorem actual_density_handoff {G C E B S : Type}
    (boundary : core.ops.function.Fn B C Usize)
    (callback : core.ops.function.FnMut S (Scheduled G C) (core.result.Result Unit E))
    (index : C → Usize) (reader : B) (bounds : ∀ a, boundary.call reader a = .ok (index a))
    (op : S → Scheduled G C → core.result.Result Unit E × S)
    (leaves : ∀ s e, callback.call_mut s e = .ok (op s e))
    (gates : Slice G) (apps : Slice C) (st : S)
    (tail : List C) (placement : List (Schedule.GateStep G C))
    (sameGates : gates.val = Schedule.native placement)
    (placed : apps.val.map (fun a => ((index a).val, a)) = Schedule.plan 0 tail placement)
    (gate : G → Matrix n) (coeff : C → Channel)
    (read : S → Matrix n) (spare : S → Option (Matrix n)) (v : Vec n)
    (initial : read st = Kraus.outer id v)
    (localStep : ∀ s e next, op s (Schedule.event e) = (.Ok (),next) →
      read next = Kraus.channel (basis n) id (operators (payload gate coeff e)) (read s))
    (tp : ∀ ops ∈ actualSteps gate coeff tail placement, TP ops)
    (precision : Precision) (normalized : mass v = 1)
    (fits : 2^n ≤ 2^64) (shots : Nat) (positive : 0 < shots) :
    try_schedule boundary callback gates apps reader st ⦃ out =>
      out = Schedule.visit op st (Schedule.source tail placement) ∧
      match out.1 with
      | .Err _ => True
      | .Ok () =>
        (diagonal (returned precision (read out.2) (spare out.2))).sum = 1 ∧
        ∃ rows, publicRows precision (read out.2) (spare out.2) shots = .ok rows ∧
          ∀ (i : Fin (2^n)) w, NativeCpuTrajectory.key () i.val = .ok i.val ∧
            ((i.val,w) ∈ rows ↔ w = trajectory (actualSteps gate coeff tail placement) v i * (shots : ℚ) ∧ 0 < w) ⦄ := by
  apply WP.spec_mono (Schedule.replay boundary callback index reader bounds op leaves gates apps st
    tail placement sameGates placed)
  intro out exactReplay
  refine ⟨exactReplay, ?_⟩
  rcases out with ⟨status, finish⟩
  cases status with
  | Err _ => trivial
  | Ok r =>
    cases r
    have visit := Schedule.visit_mixture (basis n) id rfl (fun _ _ => rfl) (fun _ _ => rfl)
      (operators ∘ payload gate coeff) op read localStep (Schedule.source tail placement)
      st finish [v] (by rw [initial]; ext i j; simp [Kraus.mix, Kraus.total]) exactReplay.symm
    have referred : read finish = planDensity (actualSteps gate coeff tail placement) v := by
      rw [density_is_history_mix, history_values]
      exact visit
    rw [actualSteps_decoded gate coeff tail placement] at tp referred ⊢
    exact same_accepted_request precision v (tail.map coeff) (placement.map (decodedStep gate coeff))
      (read finish) (spare finish) referred tp normalized fits shots positive

/-- The normalized actual trajectory state has a locally supplied storage
    relation to the unnormalized vector at its reached operator. We carry
    the same position as returned by the selected callback (a trace witness,
    not a claim about its random frequencies). -/
inductive Follows (decode : G ⊕ C → List (Matrix n)) :
    List (G ⊕ C) → Vec n → Vec n → Prop
  | done : Follows decode [] v v
  | next (i : Nat) (atIndex : (decode e)[i]? = some k)
      (rest : Follows decode es (Kraus.act (basis n) k v) next) :
      Follows decode (e :: es) v next

theorem Follows.enumerated
    (decode : G ⊕ C → List (Matrix n)) (events : List (G ⊕ C)) (v last : Vec n)
    (path : Follows decode events v last) (visited : List (ℚ × ℚ)) :
    ∃ h ∈ histories (events.map decode) [⟨v,visited⟩], h.current = last := by
  induction path generalizing visited with
  | done => exact ⟨⟨_, visited⟩, by simp [histories], rfl⟩
  | @next e k es v last i atIndex rest ih =>
    have member : k ∈ decode e := List.mem_of_getElem? atIndex
    let prior := appendBranch (decode e) k ⟨v, visited⟩
    obtain ⟨h, found, final⟩ := ih prior.reachedMasses
    refine ⟨h, ?_, final⟩
    change h ∈ histories (es.map decode) ((decode e).flatMap
      (fun op => [appendBranch (decode e) op ⟨v, visited⟩]))
    have head : prior ∈ (decode e).flatMap (fun op => [appendBranch (decode e) op ⟨v, visited⟩]) :=
      List.mem_flatMap.mpr ⟨k, member, List.mem_singleton.mpr rfl⟩
    apply histories_subset _ (small := [prior]) _ (show _ from found)
    intro row hr
    obtain rfl := List.mem_singleton.mp hr
    exact head

theorem actual_trajectory_follows_same_steps {G C E B S : Type}
    (boundary : core.ops.function.Fn B C Usize)
    (callback : core.ops.function.FnMut S (Scheduled G C) (core.result.Result Unit E))
    (index : C → Usize) (reader : B) (bounds : ∀ a, boundary.call reader a = .ok (index a))
    (op : S → Scheduled G C → core.result.Result Unit E × S)
    (leaves : ∀ s e, callback.call_mut s e = .ok (op s e))
    (gates : Slice G) (apps : Slice C) (st : S)
    (tail : List C) (placement : List (Schedule.GateStep G C))
    (sameGates : gates.val = Schedule.native placement)
    (placed : apps.val.map (fun a => ((index a).val, a)) = Schedule.plan 0 tail placement)
    (gate : G → Matrix n) (coeff : C → Channel)
    (chosen : S → G ⊕ C → S → Nat) (stored : S → Vec n → Prop) (v : Vec n)
    (initial : stored st v)
    (localStep : ∀ s u e next, stored s u → op s (Schedule.event e) = (.Ok (),next) →
      ∃ k, (operators (payload gate coeff e))[chosen s e next]? = some k ∧
        stored next (Kraus.act (basis n) k u)) :
    try_schedule boundary callback gates apps reader st ⦃ out =>
      out = Schedule.visit op st (Schedule.source tail placement) ∧
      match out.1 with
      | .Err _ => True
      | .Ok () => ∃ last, stored out.2 last ∧
        Follows (operators ∘ payload gate coeff) (Schedule.source tail placement) v last ∧
        ∃ h ∈ histories (actualSteps gate coeff tail placement) [⟨v,[]⟩], h.current = last ⦄ := by
  have success (events : List (G ⊕ C)) (s finish : S) (first : Vec n) (init : stored s first)
      (vis : Schedule.visit op s events = (.Ok (),finish)) :
      ∃ last, stored finish last ∧ Follows (operators ∘ payload gate coeff) events first last := by
    induction events generalizing s first with
    | nil =>
      simp [Schedule.visit] at vis
      exact ⟨first, vis ▸ init, .done⟩
    | cons e rest ih =>
      rcases call : op s (Schedule.event e) with ⟨tag, next⟩
      cases tag with
      | Err err => simp [Schedule.visit, call] at vis
      | Ok r =>
        cases r
        obtain ⟨k, atIndex, storedNext⟩ := localStep s first e next init call
        have tail := ih next _ storedNext (by simpa [Schedule.visit, call] using vis)
        obtain ⟨last, final, path⟩ := tail
        exact ⟨last, final, .next (chosen s e next) atIndex path⟩
  apply WP.spec_mono (Schedule.replay boundary callback index reader bounds op leaves gates apps st
    tail placement sameGates placed)
  intro out exactReplay
  refine ⟨exactReplay, ?_⟩
  rcases out with ⟨status, finish⟩
  cases status with
  | Err e => trivial
  | Ok r =>
    cases r
    obtain ⟨last, final, path⟩ := success _ st finish v initial exactReplay.symm
    exact ⟨last, final, path, path.enumerated _ _ _ _ []⟩

-- At the paired endpoint these are the same original slices, placement,
-- coefficient decoder and initial vector, not two existential executions.
theorem shared_accepted_cpu {G C E B D T : Type}
    (boundary : core.ops.function.Fn B C Usize) (index : C → Usize) (reader : B)
    (bounds : ∀ a, boundary.call reader a = .ok (index a))
    (gates : Slice G) (apps : Slice C) (tail : List C)
    (placement : List (Schedule.GateStep G C))
    (sameGates : gates.val = Schedule.native placement)
    (placed : apps.val.map (fun a => ((index a).val, a)) = Schedule.plan 0 tail placement)
    (gate : G → Matrix n) (coeff : C → Channel) (v : Vec n)
    (density : core.ops.function.FnMut D (Scheduled G C) (core.result.Result Unit E))
    (d : D) (dOp : D → Scheduled G C → core.result.Result Unit E × D)
    (dLeaves : ∀ st e, density.call_mut st e = .ok (dOp st e))
    (read : D → Matrix n) (spare : D → Option (Matrix n))
    (dInitial : read d = Kraus.outer id v)
    (dStep : ∀ st e next, dOp st (Schedule.event e) = (.Ok (),next) →
      read next = Kraus.channel (basis n) id (operators (payload gate coeff e)) (read st))
    (traj : core.ops.function.FnMut T (Scheduled G C) (core.result.Result Unit E))
    (t : T) (tOp : T → Scheduled G C → core.result.Result Unit E × T)
    (tLeaves : ∀ st e, traj.call_mut st e = .ok (tOp st e))
    (chosen : T → G ⊕ C → T → Nat) (stored : T → Vec n → Prop)
    (tInitial : stored t v)
    (tStep : ∀ st u e next, stored st u → tOp st (Schedule.event e) = (.Ok (),next) →
      ∃ k, (operators (payload gate coeff e))[chosen st e next]? = some k ∧
        stored next (Kraus.act (basis n) k u))
    (tp : ∀ ops ∈ actualSteps gate coeff tail placement, TP ops)
    (precision : Precision) (normalized : mass v = 1) (fits : 2^n ≤ 2^64)
    (shots : Nat) (positive : 0 < shots) :
    let events := Schedule.source tail placement
    let shared := actualSteps gate coeff tail placement
    (try_schedule boundary density gates apps reader d ⦃ out =>
      out = Schedule.visit dOp d events ∧
      match out.1 with
      | .Err _ => True
      | .Ok () => (diagonal (returned precision (read out.2) (spare out.2))).sum = 1 ∧
        ∃ rows, publicRows precision (read out.2) (spare out.2) shots = .ok rows ∧
          ∀ (i : Fin (2^n)) w, NativeCpuTrajectory.key () i.val = .ok i.val ∧
            ((i.val,w) ∈ rows ↔ w = trajectory shared v i * (shots : ℚ) ∧ 0 < w) ⦄) ∧
    (try_schedule boundary traj gates apps reader t ⦃ out =>
      out = Schedule.visit tOp t events ∧
      match out.1 with
      | .Err _ => True
      | .Ok () => ∃ last, stored out.2 last ∧
        Follows (operators ∘ payload gate coeff) events v last ∧
        ∃ h ∈ histories shared [⟨v,[]⟩], h.current = last ⦄) :=
  ⟨actual_density_handoff boundary density index reader bounds dOp dLeaves gates apps d tail
    placement sameGates placed gate coeff read spare v dInitial dStep tp precision normalized
    fits shots positive,
   actual_trajectory_follows_same_steps boundary traj index reader bounds tOp tLeaves gates
    apps t tail placement sameGates placed gate coeff chosen stored v tInitial tStep⟩

open Lean Elab Command in
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for endpoint in [``shared_accepted_cpu, ``actual_density_handoff, ``actual_trajectory_follows_same_steps] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do throwError "unexpected generated CPU history axiom: {endpoint} {extra}"
  logInfo "Generated shared try_schedule: same stored request in density and trajectory"

-- The regular replay opens the full joint contract. A name or axiom
-- check does not require the successful trajectory's stored outcome to be
-- the same chronological history, rather than any member of the tree.
example {G C E B D T : Type}
    (boundary : core.ops.function.Fn B C Usize) (index : C → Usize) (reader : B)
    (bounds : ∀ a, boundary.call reader a = .ok (index a))
    (gates : Slice G) (apps : Slice C) (tail : List C)
    (placement : List (Schedule.GateStep G C))
    (sameGates : gates.val = Schedule.native placement)
    (placed : apps.val.map (fun a => ((index a).val, a)) = Schedule.plan 0 tail placement)
    (gate : G → Matrix n) (coeff : C → Channel) (v : Vec n)
    (density : core.ops.function.FnMut D (Scheduled G C) (core.result.Result Unit E))
    (d : D) (dOp : D → Scheduled G C → core.result.Result Unit E × D)
    (dLeaves : ∀ st e, density.call_mut st e = .ok (dOp st e))
    (read : D → Matrix n) (spare : D → Option (Matrix n))
    (dInitial : read d = Kraus.outer id v)
    (dStep : ∀ st e next, dOp st (Schedule.event e) = (.Ok (),next) →
      read next = Kraus.channel (basis n) id (operators (payload gate coeff e)) (read st))
    (traj : core.ops.function.FnMut T (Scheduled G C) (core.result.Result Unit E))
    (t : T) (tOp : T → Scheduled G C → core.result.Result Unit E × T)
    (tLeaves : ∀ st e, traj.call_mut st e = .ok (tOp st e))
    (chosen : T → G ⊕ C → T → Nat) (stored : T → Vec n → Prop)
    (tInitial : stored t v)
    (tStep : ∀ st u e next, stored st u → tOp st (Schedule.event e) = (.Ok (),next) →
      ∃ k, (operators (payload gate coeff e))[chosen st e next]? = some k ∧
        stored next (Kraus.act (basis n) k u))
    (tp : ∀ ops ∈ actualSteps gate coeff tail placement, TP ops)
    (precision : Precision) (normalized : mass v = 1) (fits : 2^n ≤ 2^64)
    (shots : Nat) (positive : 0 < shots) :
    let events := Schedule.source tail placement
    let shared := actualSteps gate coeff tail placement
    (try_schedule boundary density gates apps reader d ⦃ out =>
      out = Schedule.visit dOp d events ∧
      match out.1 with
      | .Err _ => True
      | .Ok () => (diagonal (returned precision (read out.2) (spare out.2))).sum = 1 ∧
        ∃ rows, publicRows precision (read out.2) (spare out.2) shots = .ok rows ∧
          ∀ (i : Fin (2^n)) w, NativeCpuTrajectory.key () i.val = .ok i.val ∧
            ((i.val,w) ∈ rows ↔ w = trajectory shared v i * (shots : ℚ) ∧ 0 < w) ⦄) ∧
    (try_schedule boundary traj gates apps reader t ⦃ out =>
      out = Schedule.visit tOp t events ∧
      match out.1 with
      | .Err _ => True
      | .Ok () => ∃ last, stored out.2 last ∧
        Follows (operators ∘ payload gate coeff) events v last ∧
        ∃ h ∈ histories shared [⟨v,[]⟩], h.current = last ⦄) :=
  shared_accepted_cpu boundary index reader bounds gates apps tail placement sameGates placed
    gate coeff v density d dOp dLeaves read spare dInitial dStep traj t tOp tLeaves chosen
    stored tInitial tStep tp precision normalized fits shots positive

end CpuDensityHistory
