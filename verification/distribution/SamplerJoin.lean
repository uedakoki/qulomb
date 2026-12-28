import Check
import TerminalBatch

namespace DistributionSampler
open ConcurrentSampler TerminalRoutes CompactConsumer CompactProducer TerminalBatch

inductive Error (E : Type)
  | invalid | upstream (e : E) | decode (fault : Fault)

inductive Native (E : Type)
  | frame (f : Frame)
  | unavailable (code : Option String) (e : E)
  | failed (e : E)

-- The retained generator is opaque. Count issued native seeds independently
-- of whether the generator's state representation happens to change.
structure Ports (S A B E : Type) where
  device : String
  f64 : Bool
  convert : A → Except E B
  seed : S → BitVec 32 × S
  native : B → Metadata → BitVec 32 → Native E
  host : S → B → Metadata → S × Except E Public

variable {S A B E : Type}
abbrev Job (A : Type) := A × Metadata

def sample (crc : Checksum) (p : Ports S A B E) :
    Base (S × Nat) (Job A) (Error E) Public := fun s j =>
  let req := j.2
  let route := sourceStandard p.device p.f64 req.shots
  let host := fun (x : S × Nat) b =>
    let reply := p.host x.1 b req
    ((reply.1,x.2), reply.2.mapError Error.upstream)
  if req.shots = 0 then (s,.ok ([],fun _ => none))
  else if .invalidShotCount ∈ route .ok then (s,.error .invalid)
  else match p.convert j.1 with
    | .error e => (s,.error (.upstream e))
    | .ok b =>
      if .nextNativeSeed ∈ route .ok then
        let (seed,next) := p.seed s.1
        let after := (next,s.2+1)
        match p.native b req seed with
        | .failed e => (after,.error (.upstream e))
        | .unavailable code e =>
          if .multinomial ∈ route (.unsupported code) then host after b
          else (after,.error (.upstream e))
        | .frame f =>
          (after,(consume actual crc f.bytes req f.sparse f.dense).mapError Error.decode)
      else host s b

def issued (p : Ports S A B E) (j : Job A) : Nat :=
  if (p.convert j.1).isOk ∧
      .nextNativeSeed ∈ sourceStandard p.device p.f64 j.2.shots .ok then 1 else 0

theorem exact_seed (crc : Checksum) (p : Ports S A B E) (s : S × Nat) (j : Job A) :
    (sample crc p s j).1.2 = s.2 + issued p j := by
  unfold sample issued sourceStandard
  simp only
  split
  · simp_all
  · split
    · simp
    · split <;> simp <;> cases p.convert j.1 <;> simp [Except.isOk,Except.toBool]
      split <;> first | rfl | split <;> rfl

theorem counted (crc : Checksum) (p : Ports S A B E) {s t : S × Nat}
    {jobs : List (Job A)} {vs : List Public} (seen : Seen (sample crc p) s jobs t vs) :
    t.2 = s.2 + (jobs.map (issued p)).sum := by
  induction seen with
  | nil => simp
  | cons s next last j v js vs used _ ih =>
    have count := exact_seed crc p s j
    rw [used] at count
    simp only [List.map_cons,List.sum_cons,ih,← Nat.add_assoc]
    rw [show next.2 = _ from count]

-- No prior, output, execution history or failing index is an input.
theorem batch (crc : Checksum) (circuit state : Ports S A B E) (factory : Bool)
    (s : S × Nat) (jobs : List (Pull (Job A) (Error E))) :
    let p := if factory then state else circuit
    let out := observe factory (sample crc circuit) (sample crc state) s jobs
    Observables.Outcome (sample crc p) s jobs out ∧
    ((∃ attempted, (∃ rest, jobs = attempted.map Pull.item ++ rest) ∧
      out.cursor.2 = s.2 + (attempted.map (issued p)).sum ∧
      out.events = pulls attempted ++
        (if out.output.isOk then [.pull] else [])) ∨
    ∃ prior bad tail, jobs = prior.map Pull.item ++ bad :: tail ∧
      (∃ e, bad = .iterErr e ∨ bad = .unpackErr e) ∧
      out.cursor.2 = s.2 + (prior.map (issued p)).sum ∧ out.events = pulls prior ++ [.pull]) := by
  intro p out
  have h : Observables.Outcome (sample crc p) s jobs out := by
    have result := Observables.public_order factory (sample crc circuit) (sample crc state) s jobs
    cases factory <;> exact result
  refine ⟨h, ?_⟩
  rcases h with ⟨js,vs,eq,seen,ok,ev⟩ | ⟨prior,bad,tail,reached,vs,e,eq,seen,err,stop⟩
  · exact .inl ⟨js,⟨[],by simp [eq]⟩,counted _ _ seen,by simp [ok,ev,Except.isOk,Except.toBool]⟩
  · have c := counted _ _ seen
    cases bad with
    | iterErr x => exact .inr ⟨prior,_,tail,eq,⟨x,.inl rfl⟩,stop.2.1 ▸ c,stop.2.2⟩
    | unpackErr x => exact .inr ⟨prior,_,tail,eq,⟨x,.inr rfl⟩,stop.2.1 ▸ c,stop.2.2⟩
    | item j =>
      have last := exact_seed crc p reached j
      rw [stop.1] at last
      refine .inl ⟨prior ++ [j],⟨tail, by simp [eq]⟩,?_,?_⟩
      · simpa [c,Nat.add_assoc] using last
      · simp [err,stop.2,pulls,Except.isOk,Except.toBool]

-- A native frame is obtained only from this conversion and this issued seed.
theorem frame_result (crc : Checksum) (p : Ports S A B E) (s : S × Nat)
    (j : Job A) (b : B) (f : Frame)
    (dev : p.device = "cpu" ∨ p.device = "metal") (mode : ¬ (p.device = "cpu" ∧ p.f64))
    (pos : 0 < j.2.shots) (fits : j.2.shots < 2^32)
    (converted : p.convert j.1 = .ok b)
    (sent : p.native b j.2 (p.seed s.1).1 = .frame f) :
    let out := sample crc p s j
    out.1 = ((p.seed s.1).2,s.2+1) ∧
    (∀ why, out.2 = .error (.decode why) ↔ Rejected crc f j.2 why) ∧
    ∀ chosen : List Nat, (∀ k ∈ chosen, k < 2^j.2.qubits) → chosen.length = j.2.shots →
      0 < j.2.qubits → j.2.qubits ≤ 63 → (j.2.precision = 1 ∨ j.2.precision = 2) →
      let rs := denseRows 0 (TerminalHistogram.counts (2^j.2.qubits) chosen)
      rs.length ≤ 2^24 → f = ⟨encodeFrame crc (sourceFrameFields j.2 rs),true,true⟩ →
      ∃ pub, out.2 = .ok pub ∧ pub.1.sum = j.2.shots ∧ ∀ k, pub.2 k =
        if chosen.count k = 0 then none else some (chosen.count k) := by
  have native : p.device ∈ sourceNativeDevices := by simpa [sourceNativeDevices] using dev
  have within : j.2.shots ≤ nativeLimit := by unfold nativeLimit; omega
  have host : ¬j.2.shots > hostLimit := by unfold hostLimit; omega
  have route : sourceStandard p.device p.f64 j.2.shots .ok =
      [.convert,.nextNativeSeed,.nativeCount] := by
    simp [sourceStandard,Nat.ne_of_gt pos,host,native,mode,within]
  simp only [sample,route,Nat.ne_of_gt pos,converted,sent,↓reduceIte]
  refine ⟨rfl,?_,?_⟩
  · intro why
    rw [rejected_iff]
    change (consume actual crc f.bytes j.2 f.sparse f.dense).mapError Error.decode =
      .error (.decode why) ↔ _
    cases consume actual crc f.bytes j.2 f.sparse f.dense <;> simp [Except.mapError]
  · intro chosen valid len q width prec cap same
    obtain ⟨pub,ok,mass,keys⟩ := chosen_public crc j.2 chosen valid len fits pos q width prec cap
    refine ⟨pub,?_,mass,keys⟩
    change (consume actual crc f.bytes j.2 f.sparse f.dense).mapError Error.decode = _
    rw [same]
    exact congrArg (Except.mapError Error.decode) ok

-- The public pair supplies only the subject and shot count. On a failed
-- conversion no metadata is consumed. For a successful conversion the
-- precision is fixed by the factory and the width by that very result.
def job (p : Ports S A B E) (width : B → Nat) (j : A × Nat) : Job A :=
  (j.1,⟨if p.f64 then 2 else 1, ((p.convert j.1).toOption.map width).getD 0,j.2⟩)

def submit (crc : Checksum) (p : Ports S A B E) (width : B → Nat) :
    Base (S × Nat) (A × Nat) (Error E) Public :=
  fun s j => sample crc p s (job p width j)

theorem submitted_count (crc : Checksum) (p : Ports S A B E) (width : B → Nat)
    {s t : S × Nat} {jobs : List (A × Nat)} {vs : List Public}
    (seen : Seen (submit crc p width) s jobs t vs) :
    t.2 = s.2 + (jobs.map (issued p ∘ job p width)).sum := by
  have lifted : Seen (sample crc p) s (jobs.map (job p width)) t vs := by
    induction seen with
    | nil => exact .nil _
    | cons _ _ _ _ _ _ _ step _ ih => exact .cons _ _ _ _ _ _ _ step ih
  simpa only [List.map_map] using counted crc p lifted

-- The generator before a repeated request depends on its position. Expose
-- that cursor for every returned value and for the first failed callback.
def Report (crc : Checksum) (width : B → Nat) (p : Ports S A B E)
    (s : S × Nat) (jobs : List (Pull (A × Nat) (Error E)))
    (out : Result (S × Nat) (A × Nat) (Error E) Public) : Prop :=
    let base := submit crc p width
    (∃ (js : List (A × Nat)) (vs : List Public), jobs = js.map Pull.item ∧ out.output = .ok vs ∧
      out.cursor.2 = s.2 + (js.map (issued p ∘ job p width)).sum ∧
      ∀ i j, js[i]? = some j → ∃ before next v,
        Seen base s (js.take i) before (vs.take i) ∧
        before.2 = s.2 + ((js.take i).map (issued p ∘ job p width)).sum ∧
        base before j = (next,.ok v) ∧ vs[i]? = some v) ∨
    ∃ js : List (A × Nat), ∃ bad tail before vs e, jobs = js.map Pull.item ++ bad :: tail ∧
      Seen base s js before vs ∧ before.2 = s.2 + (js.map (issued p ∘ job p width)).sum ∧
      out.output = .error e ∧
      match bad with
      | .item j => base before j = (out.cursor,.error e) ∧
          out.cursor.2 = before.2 + issued p (job p width j) ∧ out.events = pulls js ++ [.pull,.sample j]
      | .iterErr err | .unpackErr err =>
          err = e ∧ out.cursor = before ∧ out.events = pulls js ++ [.pull]

theorem concurrent (crc : Checksum) (width : B → Nat)
    (circuit state : Ports S A B E) (factory : Bool)
    (s : S × Nat) (jobs : List (Pull (A × Nat) (Error E))) :
    let p := if factory then state else circuit
    let out := observe factory (submit crc circuit width)
      (submit crc state width) s jobs
    Report crc width p s jobs out := by
  intro p out
  unfold Report
  intro base
  have law : Observables.Outcome base s jobs out := by
    have h := Observables.public_order factory (submit crc circuit width) (submit crc state width) s jobs
    cases factory <;> exact h
  rcases law with ⟨js,vs,eq,seen,ok,_⟩ | ⟨js,bad,tail,before,vs,e,eq,seen,err,stop⟩
  · refine .inl ⟨js,vs,eq,ok,submitted_count _ _ _ seen,?_⟩
    intro i j atJob
    obtain ⟨before,next,v,prior,used,returned⟩ := Observables.result_at seen i j atJob
    exact ⟨before,next,v,prior,submitted_count _ _ _ prior,used,returned⟩
  · refine .inr ⟨js,bad,tail,before,vs,e,eq,seen,submitted_count _ _ _ seen,err,?_⟩
    cases bad with
    | iterErr | unpackErr => exact stop
    | item j =>
      have count := exact_seed crc p before (job p width j)
      rw [show sample crc p before (job p width j) = _ from stop.1] at count
      exact ⟨stop.1,count,stop.2⟩

-- The two allocation responses affect only their own stage, after the
-- immutable frame has passed validation.
theorem allocations (crc : Checksum) (raw : List Nat) (req : Metadata) (v : Public)
    (ok : consume actual crc raw req true true = .ok v) (sparse dense : Bool) :
    consume actual crc raw req sparse dense =
      if !sparse then .error (.codec .sparseAllocation)
      else if !dense then .error .denseAllocation else .ok v := by
  unfold consume decode at *
  cases layout : readLayout actual raw with
  | error => simp only [layout,Bind.bind,Except.bind,reduceCtorEq] at ok
  | ok l =>
    cases check : validate actual crc raw l with
    | error => simp only [layout,check,Bind.bind,Except.bind,reduceCtorEq] at ok
    | ok u =>
      cases u
      simp only [layout,check,Bind.bind,Except.bind,↓reduceIte,Pure.pure,Except.pure] at ok
      split at ok <;> try contradiction
      rename_i same
      cases ok
      cases sparse <;> cases dense <;>
        simp only [check,Bind.bind,Except.bind,Pure.pure,Except.pure,same,↓reduceIte] <;> rfl

#print axioms allocations
#print axioms concurrent
#print axioms frame_result

#print axioms batch
end DistributionSampler
