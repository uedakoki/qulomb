import CpuJoint

namespace DistributionImage.Selection
open CpuReturnReentry DistributionCpu DistributionSampler CompactProducer
open DistributionCuda.Entry (Surface expose)
open NativeCpuTrajectory (terminal first resolve)

-- W includes nonfinite responses. Only individual scalar operations are ports.
structure Scalar (W : Type) where
  zero : W
  widen : Rat → W
  double : Rat → W
  fromNat : Nat → W
  finite : W → Bool
  abs : W → W
  add : W → W → W
  sub : W → W → W
  mul : W → W → W
  div : W → W → W
  lt : W → W → Bool
  le : W → W → Bool

variable {W : Type} (f : Scalar W) {n : Nat}

def weights (p : Precision) (x : State n) :=
  (sourcePairs fun i side => x (i,side)).map fun z =>
    match p with
    | .f32 => NativeCpuKrausWeight.leaf32 f.mul f.add f.widen z.1 z.2
    | .f64 => NativeCpuKrausWeight.leaf64 f.mul f.add (f.double z.1) (f.double z.2)

def add (s : W × W) (v : W) :=
  let next := f.add s.1 v
  let gap := if f.le (f.abs v) (f.abs s.1) then f.add (f.sub s.1 next) v
    else f.add (f.sub v next) s.1
  (next, f.add s.2 gap)

def total (ws : List W) :=
  let s := ws.foldl (add f) (f.zero,f.zero)
  f.add s.1 s.2

def invalid (w : W) := !f.finite w || f.lt w f.zero

-- On a bad bin only the prefix accumulator has changed. No draw was made.
def checked (s : W × W) : List W → Option (W × W)
  | [] => some s
  | w :: ws => if invalid f w then none else checked (add f s w) ws

theorem interleaved (s : W × W) (ws : List W) :
    checked f s ws = if ws.any (invalid f) then none else some (ws.foldl (add f) s) := by
  induction ws generalizing s with
  | nil => rfl
  | cons w ws ih => cases h : invalid f w <;> simp [checked,h,ih]

def tick (seed : BitVec 32) (i : Nat) :=
  f.div (f.fromNat (CpuTerminalCall.draw seed i)) (f.fromNat (2^53))

-- Use the extracted strict scanner and last-positive fallback. The tags
-- distinguish bad bin, bad total, empty support and unrepresentable key.
def select (ws : List W) (seed : BitVec 32) (i : Nat) :=
  NativeCpuTrajectory.terminal f.finite (fun w => !f.lt w f.zero) (f.lt f.zero)
    f.mul f.sub f.lt f.le (total f) 0 1 2 3 (tick f seed i) ws

theorem scan (ws : List W) (seed : BitVec 32) (i : Nat) :
    select f ws seed i =
      match checked f (f.zero,f.zero) ws with
      | none => .error 0
      | some s =>
        let mass := f.add s.1 s.2
        if !f.finite mass || !f.lt f.zero mass then .error 1
        else resolve 3 2
          (first f.sub (f.lt f.zero) f.lt f.le (f.mul (tick f seed i) mass) ws)
          ((ws.zipIdx.reverse.find? (fun r => f.lt f.zero r.1)).map Prod.snd) := by
  rw [interleaved]
  simp only [select,NativeCpuTrajectory.terminal,Bool.not_not,total,show invalid f = (fun w => !f.finite w || f.lt w f.zero) from rfl]
  split <;> rfl

def pick (p : Precision) (x : State n) := select f (weights f p x)

theorem valid (p : Precision) (x : State n) (seed : BitVec 32) (ids ks : List Nat)
    (ok : ids.mapM (pick f p x seed) = .ok ks) :
    ks.length = ids.length ∧ ∀ k ∈ ks, k < 2^n := by
  refine keys_range _ ?_ ids ks ok
  intro i k h
  have bound := terminal_range _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ h
  simpa only [weights,sourcePairs,List.length_map,List.length_ofFn] using bound

-- The public standard route selects f32. The native selection law above
-- also covers f64, without redirecting a host sampler to a native port.
variable {S A : Type} {G : Nat → Type}

def allocate (reserve : StandardInput → Bool → Nat → Bool) (b : StandardInput)
    (probabilities : Bool) : Except Surface Unit :=
  let bytes := 2^b.val.width * (if probabilities then 8 else 4)
  if bytes ≥ 2^64 then .error (expose .ResourceSizeOverflow)
  else if reserve b probabilities bytes then .ok ()
  else .error (expose (.ResourceAllocationFailed bytes))

def measuredState (reserve : StandardInput → Bool → Nat → Bool)
    (commands : (b : StandardInput) → List (G b.val.width))
    (step : (b : StandardInput) → State b.val.width → G b.val.width → Except Surface (State b.val.width))
    (b : StandardInput) : Except Surface (State b.val.width) := do
  if b.val.width ≥ 64 then throw (expose .QubitCountTooLarge)
  let _ ← allocate reserve b false
  let x ← execute (step b) (commands b) (decoded b.val)
  let _ ← allocate reserve b true
  return x

theorem returned_state (reserve : StandardInput → Bool → Nat → Bool)
    (commands : (b : StandardInput) → List (G b.val.width))
    (step : (b : StandardInput) → State b.val.width → G b.val.width → Except Surface (State b.val.width))
    (b : StandardInput) (fits : b.val.width < 64) (counts : allocate reserve b false = .ok ())
    {F : Type} {host : Nat → Except Surface Unit} {width : Nat} {translate : Surface → F}
    {actual : Option (CpuWrites.Closure.Returned Surface)}
    {raw : Aeneas.Std.core.result.Result Unit Surface × State b.val.width}
    (same : Connected host width translate actual
      (execute (step b) (commands b) (decoded b.val)) raw) :
    (readBack (n := b.val.width) actual).map (fun result => do
      let x ← result
      let _ ← allocate reserve b true
      pure x) = some (measuredState reserve commands step b) := by
  rw [same.2.1]
  simp only [measuredState, Nat.not_le_of_gt fits, ↓reduceIte, counts]
  rfl

#print axioms returned_state

set_option linter.defProp false in
def public_call (crc : Checksum) (cpu : Device StandardInput Surface)
    (reserve : StandardInput → Bool → Nat → Bool)
    (commands : (b : StandardInput) → List (G b.val.width))
    (step : (b : StandardInput) → State b.val.width → G b.val.width → Except Surface (State b.val.width))
    (p : Ports S A StandardInput Surface) (s : S × Nat) (a : A) (shots : Nat)
    (pos : 0 < shots) (fits : shots < 2^32) :=
  callWith (R := State) crc
    {DistributionImage.terminal cpu commands step with
      selectError := fun _ => expose .BackendExecutionFailed}
    (measuredState reserve commands step) (pick f .f32) (valid f .f32) p s a shots pos fits

#print axioms interleaved
#print axioms scan
#print axioms public_call
end DistributionImage.Selection

namespace DistributionImage
open Aeneas.Std CpuWrites CpuGateBoundary CpuPayload DistributionCpuOwner
variable {P E N : Type}

-- The immutable circuit table is shared by direct execution and lowering.
structure Builder (E : Type) where
  gates : (n : Nat) → Nat → Slice (Operand n)
  policy : {n : Nat} → Operand n → PlanModel.Family
  max : Nat
  overflow : E
  nonMatrix : E
  missing : E
  outer : Nat → Except E Unit
  inner : Nat → Except E Unit
  round : Rat → Rat
  storage : {n : Nat} → List (Operand.Op n) → Except E Unit
  host : {n : Nat} → Nat → List (Operand.Op n) → Nat

open CpuWrites.Operand in
def lowerBlocks (b : Builder E) (ctx : Context E) {n : Nat}
    (blocks : List (PlanModel.Block (Operand n))) :=
  let targets := fun block : PlanModel.Block (Operand n) =>
    (block.payload.map target).foldl CpuPlannerRefinement.insertFirst []
  let emit := NativePlan.cpuBlock (wide ctx.precision) targets b.inner
    (CpuPlannedOutcome.assembled target get (CpuPlannedOutcome.multiply b.round))
    b.nonMatrix b.missing
  let count := CpuLoweringCount.checkedSlots b.max 0
    (blocks.map (CpuLoweringCount.slotsFor (wide ctx.precision) target))
  NativePlan.cpuPublish (NativePlan.cpuLower count b.overflow b.outer emit blocks) b.storage

def lower (b : Builder E) (ctx : Context E) {n : Nat} (gs : List (Operand n)) :=
  lowerBlocks b ctx (Refinement.collect b.policy gs)

def original (b : Builder E) (q : Request) := b.gates q.width q.circuit

structure Issued (b : Builder E) (ctx : Context E) (q : Request) where
  owner : alloc.vec.Vec (Operand.Op q.width)
  built : lower b ctx (original b q).val = .ok owner.val

def Issued.plan {b : Builder E} {ctx : Context E} {q : Request} (issued : Issued b ctx q) :
    Plan q := ⟨q.circuit,b.host q.circuit issued.owner.val⟩

variable (b : Builder E)
theorem x_not_empty (ctx : Context E) (q : Request) (t : Usize)
    (x : (b.gates q.width q.circuit).val = [Operand.named ctx t .X]) :
    (original b q).val ≠ [] := by
  rw [original,x]
  simp

#print axioms x_not_empty

theorem projected (ctx : Context E) (q : Request) (issued : Issued b ctx q) :
    issued.plan.token = q.circuit ∧
    (lower b ctx (b.gates q.width q.circuit).val).map (fun ops => (b.host q.circuit ops,ops)) =
      .ok (issued.plan.host,(alloc.vec.Vec.deref issued.owner).val) := by
  rw [show lower b ctx (b.gates q.width q.circuit).val = _ from issued.built]
  simp only [Issued.plan,Except.map,alloc.vec.Vec.deref,Slice.from_val,and_self]

#print axioms projected

def sequential (k : Runtime P E N) (ctx : Context E)
    (receipt : (q : Request) → Except E (Issued b ctx q)) : Runtime P E N :=
  {k with
    newNoReadback := fun q => (receipt q).map Issued.plan
    execute := fun {q} _ => (receipt q).bind fun pair =>
      (execute (fun x g => outcome (Operand.invoke ctx x g))
        (alloc.vec.Vec.deref pair.owner).val (decoded q)).map (retained q.precision)}

theorem issued_run (k : Runtime P E N) (ctx : Context E)
    (receipt : (q : Request) → Except E (Issued b ctx q)) (q : Request)
    {T : Type} (make : Nat → RetainedCpuPauli.Planes → PreparedAccounting.Counters → T) :
    (sequential b k ctx receipt).toStages.run q make =
      (receipt q).bind fun pair => (k.account pair.plan).bind fun counters =>
        (execute (fun x g => outcome (Operand.planned ctx x g)) pair.owner.val (decoded q)).map
          fun x => make pair.plan.host (retained q.precision x) counters := by
  simp only [Stages.run,sequential,Operand.invocation]
  cases h : receipt q with
  | error => rfl
  | ok pair =>
    simp only [Except.map,Except.bind,Slice.from_val,alloc.vec.Vec.deref]
    cases k.account pair.plan <;> cases execute (fun x g => outcome (Operand.planned ctx x g)) pair.owner.val (decoded q) <;> rfl

#print axioms issued_run

-- Consume the postcondition of plannedCall for the very vector in the receipt.
theorem issued_return (k : Runtime P E N) (ctx : Context E)
    (receipt : (q : Request) → Except E (Issued b ctx q)) (q : Request) (pair : Issued b ctx q)
    (built : receipt q = .ok pair) {F T : Type}
    (make : Nat → RetainedCpuPauli.Planes → PreparedAccounting.Counters → T)
    {host : Nat → Except E Unit} {width : Nat} {translate : E → F}
    {actual : Option (Closure.Returned E)}
    {raw : core.result.Result Unit E × State q.width}
    (same : Connected host width translate actual
      (execute (fun x g => outcome (Operand.planned ctx x g)) pair.owner.val (decoded q)) raw) :
    (readBack (n := q.width) actual).map (fun result =>
      (k.account pair.plan).bind fun counters =>
        result.map fun x => make pair.plan.host (retained q.precision x) counters) =
      some ((sequential b k ctx receipt).toStages.run q make) := by
  rw [issued_run,built,same.2.1]
  rfl

#print axioms issued_return
end DistributionImage

namespace DistributionImage.Selection
open Aeneas.Std CpuWrites CpuGateBoundary CpuPayload DistributionSampler CompactProducer
open CompactConsumer TerminalBatch TerminalRoutes AcceptedBranches CpuReturnReentry
variable {S W E F A : Type}

-- The host sampler uses the returned complex array, not the compact seed stream.
def host64 (f : Scalar W) (sum : List W → W) (close : W → W → Rat → Bool)
    (draw : S → Nat → List W → S × Except F (List Nat)) (bad : F)
    (s : S) (shots : Nat) (result : Except F (List (Rat × Rat))) : S × Except F Public :=
  match result with
  | .error e => (s,.error e)
  | .ok rows =>
    let ws := rows.map fun z => NativeCpuKrausWeight.leaf64 f.mul f.add (f.double z.1) (f.double z.2)
    if ws.any (invalid f) then (s,.error bad) else
    let t := sum ws
    if !f.finite t || !close t (f.fromNat 1) (1/10^12) then (s,.error bad) else
    let reply := draw s shots (ws.map fun w => f.div w t)
    (reply.1,reply.2.map fun counts => (counts,fun key => counts[key]?.filter (· > 0)))

-- On an accepted request neither a missing row nor a non-finite word
-- can select the decoder's default value.
theorem stored (rn : Rat → Rat) (r : AcceptedBranches.Ports E)
    (q : Request) (p : CpuReturnReentry.Precision) (samePrecision : q.precision = p) (rows : CpuContinuation.Rows)
    (split : request rn r 64 q.width q.precision (prec p) rows = .ok q.planes) :
    ∀ i : Fin (2^q.width), ∃ z, rows[i.val]? = some z ∧
      input (decoded q) (i,false) = number p z.1 ∧
      input (decoded q) (i,true) = number p z.2 := by
  have accepted : validate rn p q.width rows = .accepted := by
    unfold request at split
    simp only [samePrecision,ite_true] at split
    split at split <;> try contradiction
    split at split <;> first | assumption | contradiction
  have planes : q.planes = (rows.map Prod.fst,rows.map Prod.snd) := by
    unfold request at split
    simp only [samePrecision,accepted,ite_true,split_exact] at split
    split at split <;> try contradiction
    cases h : AcceptedBranches.allocate r (prec p) 64 rows.length <;>
      simp [h,Except.map] at split
    exact split.symm
  unfold AcceptedBranches.validate InitialStateHandoff.validateInput at accepted
  have size : rows.length = 2^q.width := by
    by_contra bad
    simp [bad] at accepted
  have scan : InitialStateHandoff.scan rn (prec p) (some (0,0))
      (rows.map (decodeRow p)) ≠ none := by
    intro bad
    simp [size,bad] at accepted
  obtain ⟨v,hv⟩ := DistributionArray.finite rn p rows _ scan
  intro i
  have hi : i.val < rows.length := by rw [size]; exact i.isLt
  have mem : rows[i.val] ∈ erase v := by rw [hv]; exact List.getElem_mem hi
  unfold erase at mem
  obtain ⟨⟨re,im⟩,_,eq⟩ := List.mem_map.mp mem
  refine ⟨_,List.getElem?_eq_getElem hi,?_⟩
  have paired := (List.zip_of_prod (xs := rows) rfl rfl).symm
  have valid : decodeRow p rows[i.val] =
      some (number p rows[i.val].1,number p rows[i.val].2) := by
    rw [← eq]
    cases p <;> simp [decodeRow,castPair] <;> exact ⟨decide_eq_true re.property,decide_eq_true im.property⟩
  simp [input,decoded,decode,samePrecision,planes,paired,List.getElem?_eq_getElem hi,valid]

#print axioms stored

theorem stored64 (rn : Rat → Rat) (r : AcceptedBranches.Ports E)
    (q : Request) (double : q.precision = .f64) (rows : CpuContinuation.Rows)
    (split : request rn r 64 q.width q.precision (prec .f64) rows = .ok q.planes) :
    ∀ i : Fin (2^q.width), ∃ z, rows[i.val]? = some z ∧
      input (decoded q) (i,false) = number .f64 z.1 ∧
      input (decoded q) (i,true) = number .f64 z.2 :=
  stored rn r q .f64 double rows split

#print axioms stored64

open GateLoop.simulator.cpu.sequence
theorem connected_call {n : Nat} (ctx : Context E) (mismatch : E)
    (gs : Slice (Operand n)) (plan : Option (Slice (Operand.Op n)))
    (v : Fin (2^n) → Rat × Rat)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    let actual := Closure.run ctx ctx.precision mismatch (banks (input v)) gs plan
    let run := match plan with
      | none => execute (fun x g => outcome (Operand.effect ctx false x g)) gs.val v
      | some ops => outcome (GateOrder.visit (Operand.planned ctx) (input v) ops.val)
    let driver := match plan with
      | none => try_gates (Operand.callback ctx) gs (input v)
      | some ops => try_gates (Operand.planCallback ctx) ops (input v)
    (∀ ops, plan = some ops → ∀ g ∈ ops.val, Operand.valid ctx g) →
    WP.spec driver (Connected host width translate actual run) := by
    intro actual run driver owner
    unfold actual driver run
    cases choice : plan with
    | none =>
      exact WP.spec_mono (direct ctx mismatch gs v host width translate) (fun _ h => h.2.2.1)
    | some ops =>
      have borrowed := Closure.plan_call ctx mismatch gs (CpuWrites.planes (input v))
        (by simp [CpuWrites.planes]) (by simp [CpuWrites.planes]) ops (owner ops choice) host width translate
      rw [CpuWrites.observe] at borrowed
      have issued := GateOrder.generated_gate_driver (Operand.planCallback ctx)
        (Operand.planned ctx) (fun x g => congrArg Aeneas.Std.Result.ok (Operand.invoke_eq ctx x g))
        ops (input v)
      have result := attach (rest := fun _ => True)
        (run := outcome (GateOrder.visit (Operand.planned ctx) (input v) ops.val))
        host width translate borrowed (WP.spec_mono issued (by
          intro raw eq
          exact ⟨by rw [tail_matches_contract,eq],trivial⟩))
      exact WP.spec_mono result (fun _ h => h.2.2.1)

theorem double_call (b : Builder E) (ctx : Context E) (precision : ctx.precision = .f64)
    (rn : Rat → Rat) (r : AcceptedBranches.Ports E) (rows : CpuContinuation.Rows)
    (q : Request) (double : q.precision = .f64)
    (basis : Option (Fin (2^q.width)))
    (split : basis = none → request rn r 64 q.width q.precision (prec .f64) rows = .ok q.planes)
    (issued : q.fusion = true → Issued b ctx q)
    (valid : ∀ h, ∀ g ∈ (issued h).owner.val, Operand.valid ctx g)
    (mismatch : E) (host : Nat → Except E Unit)
    (translate : E → F) (f : Scalar W) (sum : List W → W) (close : W → W → Rat → Bool)
    (draw : S → Nat → List W → S × Except F (List Nat)) (bad : F)
    (crc : Checksum) (p : DistributionSampler.Ports S A ((u : Request) × Option (Fin (2^u.width))) F) (a : A)
    (converted : p.convert a = .ok ⟨q,basis⟩) (s : S × Nat) (shots : Nat)
    (pos : 0 < shots) (fits : shots ≤ hostLimit) :
    let gs := original b q
    let plan := if h : q.fusion then some (alloc.vec.Vec.deref (issued h).owner) else none
    let v := basis.elim (decoded q) fun j i => if i = j then (1,0) else (0,0)
    let actual := Closure.run ctx .f64 mismatch (banks (input v)) gs plan
    let run := match plan with
      | none => execute (fun x g => outcome (Operand.effect ctx false x g)) gs.val v
      | some ops => outcome (GateOrder.visit (Operand.planned ctx) (input v) ops.val)
    let driver := match plan with
      | none => try_gates (Operand.callback ctx) gs (input v)
      | some ops => try_gates (Operand.planCallback ctx) ops (input v)
    let sampleRows := host64 f sum close draw bad
    gs = b.gates q.width q.circuit ∧ WP.spec driver (fun raw =>
      Connected host 16 translate actual run raw ∧
      (basis = none → ∀ i : Fin (2^q.width), ∃ z, rows[i.val]? = some z ∧
        input v (i,false) = number .f64 z.1 ∧ input v (i,true) = number .f64 z.2) ∧
      v = basis.elim (decode q.width (decodeRow .f64) (rows.map Prod.fst,rows.map Prod.snd))
        (fun j i => if i = j then (1,0) else (0,0)) ∧
      ∀ returned, actual.map (Closure.published host 16 translate) = some returned →
        let ports := {p with device := "cpu", f64 := true, host := fun gen _ req => sampleRows gen req.shots returned}
        let reply := sampleRows s.1 shots (publication host 16 translate run)
        submit crc ports (fun b => b.1.width) s (a,shots) =
          ((reply.1,s.2),reply.2.mapError Error.upstream)) := by
  have planes : basis = none → q.planes = (rows.map Prod.fst,rows.map Prod.snd) := by
    intro noneGiven
    specialize split noneGiven
    unfold request at split
    simp only [double,ite_true] at split
    split at split <;> try contradiction
    split at split <;> try contradiction
    rw [split_exact] at split
    cases h : AcceptedBranches.allocate r (prec .f64) 64 rows.length <;>
      simp [h,Except.map] at split
    exact split.symm
  intro gs plan v actual run driver sampleRows
  refine ⟨rfl,?_⟩
  have owner : ∀ ops, plan = some ops → ∀ g ∈ ops.val, Operand.valid ctx g := by
    intro ops chosen
    unfold plan at chosen
    split at chosen
    next enabled =>
      cases chosen
      simpa only [alloc.vec.Vec.deref,Slice.from_val] using valid enabled
    contradiction
  have connected : WP.spec driver (Connected host 16 translate actual run) := by
    unfold actual
    rw [← precision]
    have h := connected_call ctx mismatch gs plan v host 16 translate owner
    unfold driver run
    cases choice : plan <;> rw [choice] at h <;> exact h
  apply WP.spec_mono connected
  intro raw same
  refine ⟨same,?_,?_,?_⟩
  · intro noneGiven
    simpa only [v,noneGiven,Option.elim] using stored64 rn r q double rows (split noneGiven)
  · unfold v
    cases basis with
    | none => simp [decoded,double,planes rfl]
    | some => rfl
  intro returned hr
  have eq := Option.some.inj (same.2.2.1.symm.trans hr)
  cases eq
  simp [submit,job,sample,sourceStandard,Nat.ne_of_gt pos,Nat.not_lt_of_ge fits,converted]

#print axioms double_call
end DistributionImage.Selection
