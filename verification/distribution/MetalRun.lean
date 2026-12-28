import Ready

namespace DistributionRun
open DistributionPlan HostSnapshot MetalEntry MetalNumeric MetalAction MetalOrigin
open MetalInterval FusedMetal FusedMetal.Wide GateRoundoff

-- One immutable circuit, Metal f32, state-vector output. Lowering and
-- static capability are fixed by the backend kind on this route.
structure Key where
  fusedBackend : Bool
  fusion : Bool
  preDispatchOutputs : Bool
  deriving DecidableEq

structure Input (n : Nat) where
  key : Key
  start : Start (2^n)
  runtime : Runtime
  pre : HostSnapshot.Stage → Except Fault Unit
  allocate : Unit → Except Fault Unit

variable {n : Nat} (a : Arithmetic) (gates : List Source)

def circuit (q : Input n) : Circuit := ⟨n,gates,q.key.fusion,q.start⟩

def make (n : Nat) (key : Key) : Plan :=
  build a ⟨n,gates,key.fusion,.zero⟩

def request (q : Input n) : Request Key (Live Frame Handle) Plan Fault (Option (List C)) :=
  ⟨q.key,initial (circuit gates q),q.pre,q.allocate,fun p s =>
    (DeviceResources.dispatch (steps p) (visit q.runtime) (dispatch q.runtime a) p s).bind
      fun out => finish q.runtime p.len true (active out.owners)⟩

-- The hot path receives the new planes. A failed read still leaves the
-- newly installed plan available to the following request.
theorem sent (last : Option Key) (q : Input n) :
    call (make a gates n) (installed (make a gates n) last) (request a gates q) =
      match admission sourceAdmission q.pre with
      | .error e => (installed (make a gates n) last,.error e)
      | .ok () =>
        match (if last = some q.key then Except.ok () else q.allocate ()) with
        | .error e => (installed (make a gates n) last,.error e)
        | .ok () => (some (q.key,build a (circuit gates q)),result q.runtime a (circuit gates q) true) := by
  rw [current_call]
  simp only [next,request]
  cases admission sourceAdmission q.pre with
  | error => rfl
  | ok =>
    dsimp only
    by_cases hit : last = some q.key
    · simp only [hit,↓reduceIte]; rfl
    · simp only [hit,↓reduceIte]; cases q.allocate () <;> rfl

def finalPair (p : Plan) :=
  active (submittedOwners owners (sourceSubmissions owners ((schedule p).map Job.stage)))

def lastOwners (u : Owners Handle) (js : List Work) :=
  submittedOwners u (sourceSubmissions u (js.map Job.stage))

-- The last launch writes every selected cell, including in-place updates.
-- Its input is the snapshot before that launch, not the final snapshot.
private theorem last_write (rt : Runtime) (p : Plan) (x : State) (f : Format)
    (mem : Nat → Memory) (k pos : Nat) (u : Owners Handle) (v : MetalNumeric.Vector)
    (js : List Work) (nonempty : js ≠ [])
    (access : Access rt p x a f pos u v js) (ops : Steps f a p.len mem k u js) :
    let pair := active (lastOwners u js)
    Protected rt p x pair ∧ ∃ prior j, js = prior ++ [j] ∧
      let prev := lastOwners u prior
      pair = destination prev j.stage ∧
      ∀ i, i < p.len → ∀ im, Runs f p.len
        (snapshot (mem (k + prior.length)) (active prev))
        (selectPlane im (applyRow args (encode slot (packed a.cast) j) i))
        (mem (k + js.length) (selectPlane im pair) i) := by
  induction js generalizing k pos u v with
  | nil => contradiction
  | cons j js ih =>
    rw [Access] at access
    rw [Steps] at ops
    rcases access with ⟨_,_,dst,_,_,tail⟩
    cases js with
    | nil =>
      change Protected rt p x (active (MetalSchedule.advance u j.stage)) ∧ _
      rw [destination_live]
      refine ⟨dst,[],j,rfl,destination_live u j.stage,?_⟩
      intro i hi im
      change Runs _ _ _ _ (mem (k+1) (selectPlane im (active (MetalSchedule.advance u j.stage))) i)
      rw [destination_live]
      exact ops.1 i hi im
    | cons h rest =>
      obtain ⟨safe,prior,z,eq,pair,run⟩ := ih _ _ _ _ (by simp) tail ops.2
      refine ⟨safe,j::prior,z,congrArg (j :: ·) eq,pair,?_⟩
      simp only [List.length_cons] at run ⊢
      simpa only [Nat.add_assoc,Nat.add_comm 1] using! run

-- Reusable before any host read or consumer-specific interpretation.
def Written (rt : Runtime) (c : Circuit) (f : Format) (mem : Nat → Memory)
    (pair : Handle × Handle) : Prop :=
  let p := build a c
  let js := schedule p
  Protected rt p (input c) pair ∧
    ((js = [] ∧ pair = active owners ∧
      ∀ i, i < p.len → ∀ im, mem 0 (selectPlane im pair) i = component im (input c i)) ∨
     ∃ prior j, js = prior ++ [j] ∧
       let prev := lastOwners owners prior
       pair = destination prev j.stage ∧
       ∀ i, i < p.len → ∀ im, Runs f p.len (snapshot (mem prior.length) (active prev))
         (selectPlane im (applyRow args (encode slot (packed a.cast) j) i))
         (mem js.length (selectPlane im pair) i))

theorem buffers (rt : Runtime) (c : Circuit) (f : Format) (live : Live Frame Handle)
    (ok : raw rt a c = .ok live) (rate : Rate f) (inputs : domain f.radius a c)
    (mem : Nat → Memory) (copy : Uploaded (build a c) (input c) (mem 0))
    (dev : LocalDevice rt f mem (build a c) a (initial c) (schedule (build a c))) :
    Written a rt c f mem (active live.owners) := by
  obtain ⟨access,ops⟩ := raw_domain rt a c f live ok rate inputs mem copy dev
  unfold raw DeviceResources.dispatch at ok
  dsimp only at ok
  split at ok
  · contradiction
  rename_i done visited
  rw [MetalEntry.issued] at ok
  rw [(completed _ _ _ _ _ _ ok).2]
  unfold Written
  intro p js
  by_cases empty : js = []
  · change Protected rt p (input c) (active (lastOwners owners js)) ∧ _
    have same : active (lastOwners owners js) = active owners := by rw [empty]; rfl
    refine ⟨?_,.inl ⟨empty,same,?_⟩⟩
    · rw [same]
      intro im
      apply created _ _ _ _ visited
      cases im <;> simp [members,MetalEntry.planes,selectPlane,active,owners]
    · intro i hi im
      change mem 0 (selectPlane im (active (lastOwners owners js))) i = _
      rw [same]
      have h := copy im _ rfl i hi
      cases im <;> simpa [p,component,selectPlane,active,owners,show i < (build a c).len from hi] using h.symm
  · obtain ⟨safe,prior,j,eq,pair,run⟩ := last_write a rt p (input c) f mem 0 0 owners
      (lift ∘ input c) js empty access ops
    exact ⟨safe,.inr ⟨prior,j,eq,pair,by simpa only [Nat.zero_add] using! run⟩⟩

#print axioms buffers

-- No successful prefix, error location, terminal owner or vector is supplied.
def Report (q : Input n) (out : Except Fault (Option (List C))) : Prop :=
    let c := circuit gates q
    let p := build a c
    let rt := q.runtime
    match HostSnapshot.copies (visit rt p (initial c)) (steps p) with
    | .error e => out = .error e ∧ ∃ prior bad tail, steps p = prior ++ bad::tail ∧
        (∀ s ∈ prior, visit rt p (initial c) s = .ok ()) ∧ visit rt p (initial c) bad = .error e
    | .ok _ => match raw rt a c with
      | .error e => out = .error e ∧ ∃ prior job tail u, schedule p = prior ++ job::tail ∧
          run (send rt a p) (initial c) prior = .ok u ∧
          admit (atFrame rt p u.value) ⟨encode slot (packed a.cast) job,
            active u.owners,destination u.owners job.stage,p.len⟩ = .error e
      | .ok live =>
        live.owners = submittedOwners owners (sourceSubmissions owners ((schedule p).map Job.stage)) ∧
        out = finish rt p.len true (finalPair p) ∧
        match out with
        | .error e =>
          if rt.sync (finalPair p) then
            match fetch rt (finalPair p).1 with
            | .error bad => bad = e
            | .ok r => match fetch rt (finalPair p).2 with
              | .error bad => bad = e
              | .ok i => match MetalEntry.checked p.len false r with
                | .error bad => bad = e
                | .ok _ => MetalEntry.checked p.len true i = .error e
          else Fault.backend "metal synchronization failed" = e
        | .ok none => False
        | .ok (some xs) =>
          (∀ (f : Format), Rate f → ∀ mem : Nat → Memory,
            Uploaded p (input c) (mem 0) → Steps f a p.len mem 0 owners (schedule p) →
            Readback rt p.len (mem (schedule p).length) (finalPair p) →
            xs.length = 2^c.n ∧ ∀ i (inside : i < xs.length) im,
              |component im xs[i] - component im (reference (base a) c i)| ≤ budget a c i im) ∧
          ∀ (f : Format), Rate f → domain f.radius a c → ∀ mem : Nat → Memory,
            Uploaded p (input c) (mem 0) →
            LocalDevice rt f mem p a (initial c) (schedule p) →
            Readback rt p.len (mem (schedule p).length) (finalPair p) →
            Access rt p (input c) a f 0 owners (lift ∘ input c) (schedule p) ∧
            Steps f a p.len mem 0 owners (schedule p) ∧
            Written a rt c f mem (active live.owners) ∧
            (∀ i (inside : i < xs.length) im, component im xs[i] =
              mem (schedule p).length (selectPlane im (active live.owners)) i) ∧
            xs.length = 2^c.n ∧ ∀ i (inside : i < xs.length) im,
              |component im xs[i] - component im (reference (base a) c i)| ≤ budget a c i im

theorem reached (q : Input n) : Report a gates q (result q.runtime a (circuit gates q) true) := by
  let out := result q.runtime a (circuit gates q) true
  change Report a gates q out
  unfold Report
  intro c p rt
  have h := endpoint rt a c true
  dsimp only at h
  cases checked : HostSnapshot.copies (visit rt p (initial c)) (steps p) with
  | error e =>
    rw [checked] at h
    exact ⟨h,(visit_error _ _ _).mp checked⟩
  | ok =>
    rw [checked] at h
    obtain ⟨first,done⟩ := h
    cases used : raw rt a c with
    | error e =>
      rw [used] at done
      exact ⟨done,(first e).mp used⟩
    | ok live =>
      rw [used] at done
      obtain ⟨_,owner,returned⟩ := done
      refine ⟨owner,returned,?_⟩
      cases answer : out with
      | error e => exact (read_error _ _ _ _).mp (returned.symm.trans answer)
      | ok response =>
        cases response with
        | some xs =>
          refine ⟨fun f rate mem => public_error rt a c f xs answer rate mem,?_⟩
          intro f rate inputs mem copy dev read
          obtain ⟨access,ops,bound⟩ := public_domain rt a c f xs answer rate inputs mem copy dev read
          refine ⟨access,ops,buffers a rt c f live used rate inputs mem copy dev,?_,bound⟩
          have cells := (read_element _ _ _ _ read xs (returned.symm.trans answer)).2
          intro i inside im
          rw [cells i inside,owner]
          cases im <;> rfl
        | none =>
          have bad : finish rt p.len true (finalPair p) = .ok none := returned.symm.trans answer
          cases hs : rt.sync (finalPair p) <;>
            simp [finish,hs,Bind.bind,Except.bind,Pure.pure,Except.pure] at bad
          split at bad <;> cases bad

-- Prefixes are executed, including rejected requests. No assumption about
-- the cache, completed jobs or a successful prefix is needed at this index.
theorem at_request (prior tail : List (Input n)) (q : Input n) :
    let step := call (make a gates n)
    let last := (history (DistributionPlan.next (make a gates n)) none
      (prior.map (request a gates))).1
    let observed := (history step none ((prior ++ q::tail).map (request a gates))).2[prior.length]?
    match admission sourceAdmission q.pre with
    | .error e => observed = some (.error e)
    | .ok () =>
      match (if last = some q.key then Except.ok () else q.allocate ()) with
      | .error e => observed = some (.error e)
      | .ok () => ∃ out, observed = some out ∧ Report a gates q out := by
  intro step last observed
  have atIndex : observed = some (step (installed (make a gates n) last) (request a gates q)).2 := by
    unfold observed
    rw [List.map_append,List.map_cons,← List.length_map (f := request a gates) (as := prior),
      position]
    have prefix_eq : (history step none (prior.map (request a gates))).1 =
        installed (make a gates n) last := congrArg Prod.fst (sequence (make a gates n) none (prior.map (request a gates)))
    rw [prefix_eq]
  rw [atIndex]
  unfold step
  rw [sent]
  cases admission sourceAdmission q.pre with
  | error => rfl
  | ok =>
    dsimp only
    cases (if last = some q.key then Except.ok () else q.allocate ()) with
    | error => rfl
    | ok => exact ⟨_,rfl,reached a gates q⟩

#print axioms at_request
#print axioms sent
#print axioms reached
end DistributionRun
