import Distribution
import SamplerJoin

namespace DistributionBatch
open ConcurrentSampler CompactConsumer CompactProducer TerminalBatch
variable {S A : Type}

-- The input is a finite list of unpacked requests. Recover the failing item
-- from execution rather than assuming its index or an already successful batch.
theorem decoded
    {Inputs Image ABI : Type} [DecidableEq Inputs] [DecidableEq Image] [DecidableEq ABI]
    (evidence : Distribution.Evidence Inputs Image ABI)
    (joined : Distribution.joinCheck evidence = true)
    (crc : Checksum) (circuit state : Image → ABI → Attempt S A) (factory : Bool)
    (start : S) (jobs : List (A × Metadata)) :
    let attempt := (if factory then state else circuit) evidence.emitted evidence.target
    let base := pending crc attempt
    let out := observe factory (pending crc (circuit evidence.loaded evidence.runtime))
      (pending crc (state evidence.loaded evidence.runtime)) start
      (jobs.map Pull.item)
    (∃ vs, out.output = .ok vs ∧ Seen base start jobs out.cursor vs ∧
      ∀ i req, jobs[i]? = some req →
        ∃ before next value, Seen base start (jobs.take i) before (vs.take i) ∧
          base before req = (next, .ok value) ∧ vs[i]? = some value) ∨
    (∃ prior req tail reached values frame why,
      jobs = prior ++ req :: tail ∧ Seen base start prior reached values ∧
      attempt reached req = (out.cursor, frame) ∧ Rejected crc frame req.2 why ∧
      out.output = .error why ∧ out.events = pulls prior ++ [.pull, .sample req]) := by
  obtain ⟨_, pack, load, tag, abi⟩ := (Distribution.join_iff evidence).mp joined
  rw [← load, ← pack, ← abi, ← tag]
  intro attempt base out
  have h : Observables.Outcome base start (jobs.map Pull.item) out := by
    unfold base attempt out
    have projected := Observables.public_order factory
      (pending crc (circuit evidence.emitted evidence.target))
      (pending crc (state evidence.emitted evidence.target))
      start (jobs.map Pull.item)
    cases factory <;> exact projected
  rcases h with ⟨items,vs,eq,seen,ok,events⟩ | ⟨prior,bad,rest,reached,values,e,eq,seen,err,stop⟩
  · have same : jobs = items := by
      clear seen ok events
      induction jobs generalizing items with
      | nil => simpa using eq.symm
      | cons j js ih =>
        cases items with
        | nil => simp at eq
        | cons i rest =>
          simp at eq
          rw [eq.1, ih rest eq.2]
    subst items
    exact .inl ⟨vs,ok,seen,fun i req atReq => Observables.result_at seen i req atReq⟩
  · right
    have split : ∃ req tail, bad = .item req ∧ jobs = prior ++ req :: tail := by
      clear seen stop err
      induction prior generalizing jobs with
      | nil =>
        cases jobs with
        | nil => simp at eq
        | cons j js => simp at eq; exact ⟨j,js,eq.1.symm,rfl⟩
      | cons p ps ih =>
        cases jobs with
        | nil => simp at eq
        | cons j js =>
          simp at eq
          obtain ⟨q,tail,rfl,rfl⟩ := ih js eq.2
          exact ⟨q,tail,rfl,by simp [eq.1]⟩
    obtain ⟨req,tail,rfl,order⟩ := split
    obtain ⟨failed,events⟩ := stop
    cases used : attempt reached req with
    | mk next frame =>
      simp only [base, pending, used, Prod.mk.injEq] at failed
      exact ⟨prior,req,tail,reached,values,frame,e,order,seen,
        by rw [used, failed.1], (rejected_iff _ _ _ _).mpr failed.2,err,events⟩
#print axioms decoded

open DistributionSampler

-- Select both factories and the width projection from the same image.
theorem loaded {Inputs Image ABI B E : Type}
    [DecidableEq Inputs] [DecidableEq Image] [DecidableEq ABI]
    (e : Distribution.Evidence Inputs Image ABI) (joined : Distribution.joinCheck e = true)
    (crc : Checksum) (ports : Image → ABI → Bool → Ports S A B E)
    (width : Image → ABI → B → Nat) (factory : Bool) (start : S × Nat)
    (jobs : List (Pull (A × Nat) (Error E))) :
    let actualPorts := ports e.loaded e.runtime
    let actualWidth := width e.loaded e.runtime
    let out := observe factory (submit crc (actualPorts false) actualWidth)
      (submit crc (actualPorts true) actualWidth) start jobs
    Report crc (width e.emitted e.target) (ports e.emitted e.target factory) start jobs out := by
  obtain ⟨_, pack, load, tag, abi⟩ := (Distribution.join_iff e).mp joined
  rw [← load, ← pack, ← abi, ← tag]
  have h := concurrent crc (width e.emitted e.target)
    (ports e.emitted e.target false) (ports e.emitted e.target true) factory start jobs
  cases factory <;> exact h

-- A finite observation budget is not an iterator length. Exhausting it
-- gives no result. In particular it must never turn into StopIteration.
variable {I X B E : Type}
structure Iterator (I X A E : Type) where
  next : I → Except E (Option (X × I))
  unpack : X → Except E (A × Nat)

abbrev Batch (S A E : Type) :=
  List (Pull (A × Nat) (Error E)) × Result (S × Nat) (A × Nat) (Error E) Public

def consume (it : Iterator I X A E) (base : Base (S × Nat) (A × Nat) (Error E) Public) :
    Nat → I → S × Nat → Option (Batch S A E)
  | 0, _, _ => none
  | fuel+1, i, s =>
    match it.next i with
    | .error e => some ([.iterErr (.upstream e)],⟨s,[.pull],.error (.upstream e)⟩)
    | .ok none => some ([],⟨s,[.pull],.ok []⟩)
    | .ok (some (x,j)) => match it.unpack x with
      | .error e => some ([.unpackErr (.upstream e)],⟨s,[.pull],.error (.upstream e)⟩)
      | .ok req =>
        match base s req with
        | (after,.error e) => some ([.item req],⟨after,[.pull,.sample req],.error e⟩)
        | (after,.ok v) => (consume it base fuel j after).map fun (jobs,later) =>
          (.item req::jobs,⟨later.cursor,.pull::.sample req::later.events,later.output.map (v :: ·)⟩)

theorem replay (it : Iterator I X A E) (base : Base (S × Nat) (A × Nat) (Error E) Public)
    (fuel : Nat) (i : I) (s : S × Nat) (b : Batch S A E)
    (done : consume it base fuel i s = some b) : b.2 = run base s b.1 := by
  induction fuel generalizing i s b with
  | zero => simp [consume] at done
  | succ fuel ih =>
    rw [consume] at done
    split at done
    · cases done; rfl
    · cases done; rfl
    · split at done
      · cases done; rfl
      · split at done
        · rename_i h
          cases done
          simp [run,h]
        · rename_i h
          obtain ⟨tail,seen,rfl⟩ := Option.map_eq_some_iff.mp done
          simp only [run,h,ih _ _ _ seen]

-- If more observations are needed, every pull so far unpacked and
-- sampled successfully. No failure or exhaustion is hidden by the bound.
inductive More (it : Iterator I X A E) (base : Base (S × Nat) (A × Nat) (Error E) Public) :
    Nat → I → S × Nat → Prop where
  | zero (i s) : More it base 0 i s
  | step {i s x j req after v n} :
    it.next i = .ok (some (x,j)) → it.unpack x = .ok req → base s req = (after,.ok v) →
    More it base n j after → More it base (n+1) i s

theorem pending_success (it : Iterator I X A E)
    (base : Base (S × Nat) (A × Nat) (Error E) Public) (fuel : Nat) (i : I) (s : S × Nat)
    (pending : consume it base fuel i s = none) : More it base fuel i s := by
  induction fuel generalizing i s with
  | zero => exact .zero _ _
  | succ fuel ih =>
    rw [consume] at pending
    split at pending <;> try contradiction
    split at pending <;> try contradiction
    split at pending <;> try contradiction
    exact .step (by assumption) (by assumption) (by assumption) (ih _ _ (Option.map_eq_none_iff.mp pending))

theorem iterated {Inputs Image ABI : Type}
    [DecidableEq Inputs] [DecidableEq Image] [DecidableEq ABI]
    (e : Distribution.Evidence Inputs Image ABI) (joined : Distribution.joinCheck e = true)
    (crc : Checksum) (ports : Image → ABI → Bool → Ports S A B E)
    (width : Image → ABI → B → Nat) (factory : Bool) (start : S × Nat)
    (it : Iterator I X A E) (i : I) (fuel : Nat) :
    let base := submit crc (ports e.loaded e.runtime factory) (width e.loaded e.runtime)
    match consume it base fuel i start with
    | none => More it base fuel i start
    | some b => Report crc (width e.emitted e.target) (ports e.emitted e.target factory)
        start b.1 b.2 := by
  intro base
  cases h : consume it base fuel i start with
  | none => exact pending_success it base fuel i start h
  | some b =>
    dsimp only
    rw [replay it base fuel i start b h]
    have result := loaded e joined crc ports width factory start b.1
    cases factory <;> exact result

#print axioms loaded
#print axioms iterated
end DistributionBatch
