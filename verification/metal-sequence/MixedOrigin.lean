import Refinement
import DiagonalProof
import Schedule

namespace MetalOrigin
open PlanModel MetalSchedule

abbrev Command G D := DiagonalProof.Op D (Block G)

-- The diagonal producer encodes the same run.gates() in order. Non-diagonal
-- commands keep their own lowered block; they never advance the table cursor.
def command (encode : G → D) (b : Block G) : Command G D :=
  if b.kind = .diagonal then .run (b.payload.map encode) else .barrier b

def selected (encode : G → D) (blocks : List (Block G)) : List (Command G D) :=
  let ops := blocks.map (command encode)
  DiagonalProof.dispatch (DiagonalProof.upload ops) 0 ops

theorem selected_origin (encode : G → D) (blocks : List (Block G)) :
    selected encode blocks = blocks.map (command encode) := by
  simpa [selected] using
    DiagonalProof.host_dispatch_exact (blocks.map (command encode)) []

-- Disjoint original circuit intervals and diagonal table intervals use
-- different coordinates. This connects an arbitrary reached planned block to
-- the corresponding selected command, without comparing the two offsets.
theorem selected_interval (policy : G → Family) (encode : G → D)
    (source : List G) (before suffix : List (Block G)) (b : Block G)
    (split : Refinement.collect policy source = before ++ b :: suffix) :
    let first := (before.flatMap Block.payload).length
    b.payload = (source.drop first).take b.payload.length ∧
      (selected encode (Refinement.collect policy source))[before.length]? = some (command encode b) := by
  dsimp
  have ordered := PlanModel.source_order policy source
  rw [← Refinement.collected, split] at ordered
  constructor
  · simp only [List.flatMap_append, List.flatMap_cons] at ordered
    simp [← ordered]
  · simp [selected_origin, split]

-- A selected diagonal command submits one in-place launch. For the other
-- admitted blocks the identified native leaf supplies a nonempty launch list,
-- not a fictitious single swap for a multi-chunk run. A fully elided lowering
-- is not in this conditional contract.
def expectedStages (other : Block G → Stage × List Stage) (b : Block G) : List Stage :=
  if b.kind = .diagonal then [.inPlace] else (other b).1 :: (other b).2

abbrev Owners H := Banks H × Banks H

-- Independent bank rule: a complete out-of-place launch makes its designated
-- destination live, and the old live bank becomes that operation's workspace.
private def expectedMove (p : Owners H) : Stage → Owners H
  | .inPlace => p
  | .fused =>
    (⟨p.1.fused, p.1.active, p.1.unitary⟩, ⟨p.2.fused, p.2.active, p.2.unitary⟩)
  | .unitary =>
    (⟨p.1.unitary, p.1.fused, p.1.active⟩, ⟨p.2.unitary, p.2.fused, p.2.active⟩)

private theorem source_move : (advance : Owners H → Stage → Owners H) = expectedMove := by
  funext p stage
  cases stage <;> rfl

-- A raw handle identifies one physical plane, not a logical bank name.
-- The allocator supplies real/imaginary pairs for each bank role.
def issuedPair (issued : List (H × H)) (real imag : H) : Prop :=
  (real, imag) ∈ issued ∧ real ≠ imag

structure Owns (issued : List (H × H)) (p : Owners H) : Prop where
  realUnique : p.1.distinct
  imagUnique : p.2.distinct
  active : issuedPair issued p.1.active p.2.active
  fused : issuedPair issued p.1.fused p.2.fused
  unitary : issuedPair issued p.1.unitary p.2.unitary

private theorem move_owns (st : Stage) (h : Owns issued p) :
    Owns issued (expectedMove p st) := by
  cases st with
  | inPlace => exact h
  | fused =>
    exact ⟨p.1.run_distinct .fused true h.realUnique,
      p.2.run_distinct .fused true h.imagUnique, h.fused, h.active, h.unitary⟩
  | unitary =>
    exact ⟨p.1.run_distinct .unitary true h.realUnique,
      p.2.run_distinct .unitary true h.imagUnique, h.unitary, h.fused, h.active⟩

private theorem owns_stages (stages : List Stage) (h : Owns issued p) :
    Owns issued (stages.foldl expectedMove p) := by
  induction stages generalizing p with
  | nil => exact h
  | cons st tail ih => exact ih (move_owns st h)

structure Submission (H : Type) where
  stage : Stage
  before : Owners H
  after : Owners H

structure Live (V H : Type) where
  value : V
  owners : Owners H

structure Completed (V H : Type) where
  value : V
  submissions : List (Submission H)

-- A local successful callback must expose its observed submission edges.
-- Existing host inspection records these kinds/bank transitions; each supplied
-- edge must actually be the ActualMetalSchedule effect for its own input.
inductive SourceTrace : Owners H → List Stage → List (Submission H) → Prop where
  | done (s) : SourceTrace s [] []
  | submit {s stage rest tail} : SourceTrace (advance s stage) rest tail →
      SourceTrace s (stage :: rest) (⟨stage, s, advance s stage⟩ :: tail)

-- Build the expected full receipt to check the captured host's active input
-- and submitted output edges; the actual captured fields are compared below
-- in a generated typed witness, not taken from this construction.
def sourceSubmissions (s : Owners H) : List Stage → List (Submission H)
  | [] => []
  | stage :: rest =>
      let next := advance s stage
      ⟨stage, s, next⟩ :: sourceSubmissions next rest

theorem trace_source (s : Owners H) (stages : List Stage) :
    SourceTrace s stages (sourceSubmissions s stages) := by
  induction stages generalizing s with
  | nil => exact .done s
  | cons stage rest ih => exact .submit (ih _)

def submittedOwners (start : Owners H) (trace : List (Submission H)) : Owners H :=
  trace.foldl (fun _ mark => mark.after) start

-- No submitted edge leaves its input live; this is not a valid receipt
-- for a block classified as submitting a launch.
theorem no_submission (s : Owners H) :
    SourceTrace s [] [] ∧ submittedOwners s [] = s := ⟨.done s, rfl⟩

private theorem receipt_owners (seen : SourceTrace start stages trace) :
    submittedOwners start trace = stages.foldl expectedMove start := by
  induction seen with
  | done => rfl
  | submit prior ih => simpa [submittedOwners, source_move] using ih

abbrev Call G D V H E :=
  Block G → Command G D → Live V H → Except E (Completed V H)

-- Success uses the endpoint carried by the actual modeled receipt, not
-- another run of an expected schedule from the original owners.
def launch (call : Call G D V H E)
    (b : Block G) (c : Command G D) (s : Live V H) : Except E (Live V H) :=
  (call b c s).map fun r => ⟨r.value, submittedOwners s.owners r.submissions⟩

def routed (encode : G → D) (call : Call G D V H E)
    (blocks : List (Block G)) : List (Live V H → Except E (Live V H)) :=
  List.zipWith (launch call) blocks (selected encode blocks)

theorem routed_origin (encode : G → D) (call : Call G D V H E)
    (blocks : List (Block G)) :
    routed encode call blocks = blocks.map (fun b => launch call b (command encode b)) := by
  rw [routed, selected_origin]
  induction blocks with
  | nil => rfl
  | cons b tail ih => simp [ih]

def LocalAction (encode : G → D) (kind : Block G → Stage × List Stage)
    (call : Call G D V H E) (act : V → G → V) (b : Block G) : Prop :=
  ∀ s, ∃ trace, call b (command encode b) s = .ok ⟨b.payload.foldl act s.value, trace⟩ ∧
    SourceTrace s.owners (expectedStages kind b) trace

private theorem run_blocks (encode : G → D) (kind : Block G → Stage × List Stage)
    (call : Call G D V H E) (act : V → G → V)
    (blocks : List (Block G)) (s : Live V H)
    (localAction : ∀ b ∈ blocks, LocalAction encode kind call act b) :
    tryStages s (routed encode call blocks) =
      .ok ⟨exactAction act (blocks.flatMap Block.payload) s.value,
        (blocks.flatMap (expectedStages kind)).foldl expectedMove s.owners⟩ := by
  rw [routed_origin]
  induction blocks generalizing s with
  | nil => rfl
  | cons b tail ih =>
    obtain ⟨trace, launched, seen⟩ := localAction b List.mem_cons_self s
    simp only [List.map_cons, tryStages, launch, launched, Except.map, Except.bind,
      List.flatMap_cons, List.foldl_append, receipt_owners seen]
    rw [ih _ (fun c hc => localAction c (List.mem_cons_of_mem b hc))]
    simp [exactAction, List.foldl_append]

-- The last live pair, not a spare or prior generation, is offered to the
-- already checked sync/length/decoder receipt. Map does not publish an error.
def publish (read : H → H → V → Except E (List C × List C)) (s : Live V H) :
    Except E (List (C × C)) :=
  (read s.owners.1.active s.owners.2.active s.value).map fun (re, im) => re.zip im

-- The same publication boundary is consumed by the general composition and
-- by the concrete emitted Rust host record. It passes two distinct raw IDs.
theorem publish_owned (read : H → H → V → Except E (List C × List C))
    (s : Live V H) (h : Owns issued s.owners) :
    issuedPair issued s.owners.1.active s.owners.2.active ∧
    publish read s = (read s.owners.1.active s.owners.2.active s.value).map
      (fun (re, im) => re.zip im) :=
  ⟨h.active, rfl⟩

theorem submitted_public (read : H → H → V → Except E (List C × List C))
    (v : V) (h : Owns issued start) (seen : SourceTrace start stages trace) :
    let final := submittedOwners start trace
    issuedPair issued final.1.active final.2.active ∧
    publish read ⟨v, final⟩ = (read final.1.active final.2.active v).map
      (fun (re, im) => re.zip im) := by
  dsimp
  have live : Owns issued (submittedOwners start trace) := by
    rw [receipt_owners seen]
    exact owns_stages stages h
  simpa using (publish_owned read ⟨v, submittedOwners start trace⟩ live)

-- The native readback validates both lengths before publication. Under that
-- boundary, zipping cannot discard a lane or change the public basis index.
theorem published_basis (re im : List C) (n : Nat)
    (reSize : re.length = n) (imSize : im.length = n) :
    ∀ i (inside : i < n), (re.zip im)[i]? = some (re[i]'(by omega), im[i]'(by omega)) := by
  intro i inside
  have valid : i < (re.zip im).length := by simpa [reSize, imSize] using inside
  rw [List.getElem?_eq_getElem valid, List.getElem_zip]

/-- The compiler and driver boundaries are local. Given the audited planner
    classification, the source-derived collection supplies the whole original
    stream. For each admitted lowered block the kernel implements its own
    exact action; the readback port still expresses synchronized same-buffer
    byte/representation and PyO3 publication premises, not arbitrary FP/ABI. -/
theorem original_public (policy : G → Family) (encode : G → D) (kind : Block G → Stage × List Stage)
    (call : Call G D V H E)
    (read : H → H → V → Except E (List C × List C)) (act : V → G → V)
    (source : List G) (s : Live V H) (owned : Owns issued s.owners)
    (localAction : ∀ b ∈ Refinement.collect policy source, LocalAction encode kind call act b) :
    let blocks := Refinement.collect policy source
    let owners := (blocks.flatMap (expectedStages kind)).foldl expectedMove s.owners
    issuedPair issued owners.1.active owners.2.active ∧
      (tryStages s (routed encode call blocks)).bind (publish read) =
        (read owners.1.active owners.2.active (exactAction act source s.value)).map
          (fun (re, im) => re.zip im) := by
  dsimp
  rw [run_blocks _ _ _ _ _ _ localAction]
  dsimp only [Except.bind]
  have ordered : (Refinement.collect policy source).flatMap Block.payload = source := by
    rw [Refinement.collected, source_order]
  rw [ordered]
  simpa using publish_owned read
    ⟨exactAction act source s.value,
      ((Refinement.collect policy source).flatMap (expectedStages kind)).foldl expectedMove s.owners⟩
    (owns_stages _ owned)

-- Bind the public continuation as well: a typed failure of the first reached
-- launch never calls the reader, even if subsequent modeled stages could succeed.
theorem first_failure (s p : Live V H) (pre rest : List (Live V H → Except E (Live V H)))
    (failed : Live V H → Except E (Live V H)) (error : E)
    (read : H → H → V → Except E (List C × List C))
    (prior : tryStages s pre = .ok p) (bad : failed p = .error error) :
    (tryStages s (pre ++ failed :: rest)).bind (publish read) = .error error := by
  rw [terminal_error s p pre rest error failed prior bad]
  rfl

-- This ordinary consumer fixes the user-visible result shape independently of
-- the theorem headers. Merely keeping the names and printing their axioms is
-- not sufficient: the selected occurrence, paired ordered output and first
-- rejected result must each provide usable evidence.
example (policy : G → Family) (encode : G → D) (kind : Block G → Stage × List Stage)
    (call : Call G D V H E)
    (read : H → H → V → Except E (List C × List C)) (act : V → G → V)
    (source : List G) (s : Live V H) (owned : Owns issued s.owners)
    (localAction : ∀ b ∈ Refinement.collect policy source, ∀ s,
      ∃ trace, call b (command encode b) s = .ok ⟨b.payload.foldl act s.value, trace⟩ ∧
        SourceTrace s.owners (expectedStages kind b) trace)
    (before after : List (Block G)) (b : Block G)
    (split : Refinement.collect policy source = before ++ b :: after)
    (pre rest : List (Live V H → Except E (Live V H))) (p : Live V H)
    (reject : Live V H → Except E (Live V H)) (error : E)
    (prior : tryStages s pre = .ok p) (bad : reject p = .error error) :
    let blocks := Refinement.collect policy source
    let finalBanks := (blocks.flatMap (expectedStages kind)).foldl expectedMove s.owners
    b.payload = (source.drop (before.flatMap Block.payload).length).take b.payload.length ∧
      (selected encode blocks)[before.length]? = some (command encode b) ∧
      ((finalBanks.1.active, finalBanks.2.active) ∈ issued ∧
        finalBanks.1.active ≠ finalBanks.2.active) ∧
      (tryStages s (routed encode call blocks)).bind (publish read) =
        (read finalBanks.1.active finalBanks.2.active (source.foldl act s.value)).map
          (fun (re, im) => re.zip im) ∧
      (tryStages s (pre ++ reject :: rest)).bind (publish read) = .error error := by
  obtain ⟨span, occurrence⟩ := selected_interval policy encode source before after b split
  obtain ⟨banks, result⟩ := original_public policy encode kind call read act source s owned
    localAction
  exact ⟨span, occurrence, banks, result, first_failure s p pre rest reject error read prior bad⟩

-- The fixed compatible fused witness assumes distinct initial banks, exposes
-- one actual recorded edge and demands publication from the old fused bank.
-- In particular, an omitted non-diagonal schedule or an ignored receipt cannot
-- change both sides of this ordinary obligation in the same way.
example (g : G) (real imag : Banks H) (encode : G → D) (v : V)
    (call : Call G D V H E) (read : H → H → V → Except E (List C × List C)) :
    let b : Block G := ⟨.fused, [g]⟩
    let out : Owners H := (⟨real.fused, real.active, real.unitary⟩,
      ⟨imag.fused, imag.active, imag.unitary⟩)
    let receipt : Submission H := ⟨.fused, (real, imag), out⟩
    expectedStages (fun _ => (.fused, [])) b = [.fused] ∧
    SourceTrace (real, imag) [.fused] [receipt] ∧
    (call b (command encode b) ⟨v, (real, imag)⟩ = .ok ⟨v, [receipt]⟩ →
      (launch call b (command encode b) ⟨v, (real, imag)⟩).bind (publish read) =
        (read real.fused imag.fused v).map (fun (re, im) => re.zip im)) := by
  dsimp
  refine ⟨rfl, SourceTrace.submit (.done _), ?_⟩
  intro received
  simp [launch, received, submittedOwners, publish, Except.map, Except.bind]

#print axioms submitted_public
#print axioms selected_interval
#print axioms original_public
#print axioms published_basis
#print axioms first_failure
end MetalOrigin
