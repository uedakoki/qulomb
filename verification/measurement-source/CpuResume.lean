import SeedOrigin
import CpuGateResume
import ResumeSource

namespace CpuResume
open Aeneas Aeneas.Std CpuShotTrace CpuMeasurementCallback CpuShotClosure CpuCollapseSurvivor
open CpuJointMeasurement CpuContinuation
open CpuMixedSchedule (Basis)
variable {n : Nat}

-- A gate sees the two planes at the same array offset. The list index is
-- the enumerated slot in the measurement callback, not a classical bit.
def read (zero : A) (s : State A) (i : Basis n) : Cell A :=
  (s[i.val]?.map Prod.snd).getD (zero, zero)

def rows (v : Basis n → Cell A) : State A := List.ofFn fun i => (i.val, v i)

theorem read_rows (zero : A) (v : Basis n → Cell A) : read zero (rows v) = v := by
  funext i
  simp [read, rows, i.isLt]

abbrev Failure := Sum Fault GpuShotPublication.Fault

def view : Failure → PublicFault × GpuShotPublication.ErrorView
  | .inl why => match publicFault why with
    | .invalidCircuit => (.invalidCircuit, ⟨"invalid_input", "invalid", none, none⟩)
    | .execution => (.execution, GpuShotPublication.publicError .backend)
  | .inr why => (.execution, GpuShotPublication.publicError why)

-- The resource checks run before any shot. Both estimates use zero sparse
-- bytes. All addends are nonnegative, so the final bound checks every prefix.
inductive Refusal where
  | overflow
  | runtime (fault : GpuShotPublication.Fault)

def reason : Refusal → PublicFault × GpuShotPublication.ErrorView
  | .overflow => (.invalidCircuit, ⟨"invalid_input", "invalid", none, none⟩)
  | .runtime fault => view (.inr fault)

structure Resources where
  required : Except Refusal Nat
  snapshot : Except Refusal Unit
  stored : Except Refusal Nat
  allocate : Except Refusal Unit

def estimate (wide : Bool) (n scratch limbs bytes : Nat) : Except Refusal Unit :=
  let state := 2^n * (if wide then 16 else 8)
  let temporary := state + scratch * 8 + limbs * 8 + 8
  if bytes + temporary < 2^64 then .ok () else .error .overflow

def reserve (wide : Bool) (n scratch limbs : Nat) (r : Resources) : Except Refusal Unit := do
  estimate wide n scratch limbs (← r.required)
  r.snapshot
  estimate wide n scratch limbs (← r.stored)
  r.allocate

-- Positive shots only. The callback is the extracted visitor below.
def enter (ready : Except Refusal Unit) (seed : Option Cursor) (clock : Option (BitVec 128))
    (pid : BitVec 32) (nonce : Cursor) (batch : Cursor → A) :=
  match ready with
  | .error e => Except.error (reason e)
  | .ok () =>
    match (SeedOrigin.initialize_rng seed clock pid nonce).1 with
    | .error .beforeEpoch => .error (reason (.runtime .backend))
    | .ok cursor => .ok (batch cursor)

theorem preflight (wide : Bool) (n scratch limbs : Nat) (r : Resources)
    (seed : Option Cursor) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : Cursor)
    (batch : Cursor → A) (fault : Refusal) (failed : reserve wide n scratch limbs r = .error fault) :
    enter (reserve wide n scratch limbs r) seed clock pid nonce batch =
      .error (match fault with
        | .overflow => (.invalidCircuit, ⟨"invalid_input", "invalid", none, none⟩)
        | .runtime e => (.execution, GpuShotPublication.publicError e)) := by
  cases fault <;> simp only [failed, enter] <;> rfl

theorem overflow_first (wide : Bool) (n scratch limbs bytes : Nat) (r : Resources)
    (required : r.required = .ok bytes)
    (large : 2^64 ≤ bytes + (2^n * (if wide then 16 else 8) + scratch * 8 + limbs * 8 + 8))
    (seed : Option Cursor) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : Cursor)
    (batch : Cursor → A) :
    enter (reserve wide n scratch limbs r) seed clock pid nonce batch =
      .error (.invalidCircuit, ⟨"invalid_input", "invalid", none, none⟩) := by
  apply preflight _ _ _ _ _ _ _ _ _ _ .overflow
  simp only [reserve, required, Bind.bind, Except.bind, estimate, ite_eq_right (Nat.not_lt_of_ge large)]

theorem stored_overflow (wide : Bool) (n scratch limbs first bytes : Nat) (r : Resources)
    (required : r.required = .ok first) (fits : estimate wide n scratch limbs first = .ok ())
    (copied : r.snapshot = .ok ()) (stored : r.stored = .ok bytes)
    (large : 2^64 ≤ bytes + (2^n * (if wide then 16 else 8) + scratch * 8 + limbs * 8 + 8))
    (seed : Option Cursor) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : Cursor)
    (batch : Cursor → A) :
    enter (reserve wide n scratch limbs r) seed clock pid nonce batch =
      .error (.invalidCircuit, ⟨"invalid_input", "invalid", none, none⟩) := by
  apply preflight _ _ _ _ _ _ _ _ _ _ .overflow
  simp only [reserve, required, Bind.bind, Except.bind, fits, copied, stored]
  simp only [estimate, ite_eq_right (Nat.not_lt_of_ge large)]

-- Neither state nor scratch is allocated by this size-only counterexample.
theorem sixty (bytes : Nat) (r : Resources) (required : r.required = .ok bytes)
    (pid : BitVec 32) (nonce : Cursor) (batch : Cursor → A) :
    enter (reserve false 60 (2^60) 1 r) none none pid nonce batch =
      .error (.invalidCircuit, ⟨"invalid_input", "invalid", none, none⟩) := by
  exact overflow_first false 60 (2^60) 1 bytes r required
    (Nat.le_trans (by decide : 2^64 ≤ 2^60 * 8 + 2^60 * 8 + 1 * 8 + 8)
      (Nat.le_add_left _ bytes)) none none pid nonce batch

theorem no_shot (pid : BitVec 32) (nonce : Cursor) (batch : Cursor → A) :
    enter (.ok ()) none none pid nonce batch =
      .error (.execution, ⟨"backend_execution_failed", "runtime", none, none⟩) := rfl

private theorem scan_bound (a : S → T → Option Bool × S) (xs : List T)
    (s : S) (j i : Nat) (last : Option Nat) (prior : last = some i → i < j)
    (chosen : (SourceScan.visit a s j last xs).1 = some i) : i < j + xs.length := by
  induction xs generalizing s j last with
  | nil => exact prior chosen
  | cons x xs ih =>
    rw [List.length_cons, ← Nat.add_assoc, Nat.add_right_comm j xs.length 1]
    rw [SourceScan.visit] at chosen
    rcases h : a s x with ⟨_|(_|_), next⟩ <;> rw [h] at chosen
    · exact ih next _ last (fun e => Nat.lt_succ_of_lt (prior e)) chosen
    · exact ih next _ (some j) (by intro e; cases e; omega) chosen
    · change some j = some i at chosen
      cases chosen
      omega

theorem sample_bound (f : Binary64) (plane : Plane A) (state : State A) (targets : List Nat)
    (scratch : Nat) (seed : Cursor) (i : Nat)
    (ok : (sample f plane state targets scratch seed).1 = .ok i) :
    i < 2^64 := by
  unfold sample at ok
  split at ok
  · contradiction
  next width =>
    split at ok
    · contradiction
    rw [selector_checked] at ok
    split at ok
    · contradiction
    dsimp only at ok
    split at ok
    · contradiction
    cases h : (SourceScan.visit (event f)
      (f.mul (draw f seed) (weightedTotal f (bins f plane state targets (2^targets.length))))
      0 none (bins f plane state targets (2^targets.length))).1 with
    | none => simp [h] at ok
    | some k =>
      have bound := scan_bound _ _ _ _ _ _ (by simp) h
      simp [bins] at bound
      simp [h] at ok
      subst k
      exact bound.trans_le (Nat.pow_le_pow_right (by decide) (show targets.length ≤ 64 by omega))

-- Both sides of a measurement use the same dispatcher. The two pair
-- loops additionally have a local, bit-exact coordinate theorem.
abbrev Op (G : Type) (n : Nat) := Sum G (Gate n)

def native (p : CpuReturnReentry.Precision) (zero : A)
    (base : Ops (Op G n) (State A) Failure) : Ops (Op G n) (State A) Failure :=
  { base with gate := fun s g => match g with
    | .inl g => base.gate s (.inl g)
    | .inr g => .ok (rows (step p (read zero s) g)) }

def barrier (gs : List (Gate n)) : List (Op G n) := gs.map Sum.inr

theorem moved (p : CpuReturnReentry.Precision) (zero : A)
    (base : Ops (Op G n) (State A) Failure) (gs : List (Gate n)) (s out : State A)
    (ok : (barrier gs).foldlM (native p zero base).gate s = .ok out) (i : Basis n) :
    read zero out (gs.foldl (fun j g => dest g j) i) = read zero s i := by
  have eq : read zero out = gs.foldl (step p) (read zero s) := by
    induction gs generalizing s with
    | nil => cases ok; rfl
    | cons g gs ih =>
      change (barrier gs).foldlM (native p zero base).gate
        (rows (step p (read zero s) g)) = .ok out at ok
      rw [ih _ ok, read_rows, List.foldl_cons]
  rw [eq, forward]

def prefixed (ops : Ops G A E) (before : List G) : Ops G A E :=
  { ops with newState := ops.newState.bind fun s => before.foldlM ops.gate s }

theorem prefix_next (ops : Ops G A E) (before : List G) (rest : List (Command G)) (seed : Cursor) :
    next ops (before.map .gate ++ rest) seed = next (prefixed ops before) rest seed := by
  have unchanged : ∀ s key rng, commands (prefixed ops before) s key rng rest =
      commands ops s key rng rest := by
    induction rest with
    | nil => intros; rfl
    | cons cmd tail ih =>
      intro s key rng
      cases cmd <;> simp only [commands, ih] <;> rfl
  unfold next
  simp only [unchanged, commands_gate_block]
  change _ = ops.newWords.bind fun key => (ops.newState.bind fun s =>
    before.foldlM ops.gate s).bind fun state => commands ops state key seed rest
  cases ops.newWords <;> cases ops.newState <;> rfl

theorem prefix_complete (ops : Ops G A E) (before : List G) (rest : List (Command G))
    {rs seed keys final} (done : Complete ops (before.map .gate ++ rest) rs seed keys final) :
    Complete (prefixed ops before) rest rs seed keys final := by
  induction done with
  | done => exact .done
  | step first committed _ ih => exact .step (by rw [← prefix_next]; exact first) committed ih

def prec (wide : Bool) : CpuReturnReentry.Precision := if wide then .f64 else .f32

section
variable (wide : Bool) (widen : BitVec 32 → Word) (narrow : Word → BitVec 32)
    (base : Ops (Op G n) (State (PlaneStorage wide)) Failure)
    (f : Binary64) (scratch limbs : Nat) (before : List (Op G n))
    (m : PairLayout) (after : List (Op G n))

local notation "pl" => measuredPlane wide widen narrow
local notation "start" => native (prec wide) (Plane.zero pl) base
local notation "cpu" => represented (expected start limbs (fresh wide (2^n))) f pl wide scratch Sum.inl
local notation "pairOps" => prefixed cpu before
local notation "program" => List.map Command.gate before ++ circuit m after

private theorem once (st : State (PlaneStorage wide)) (ts : List Nat) (s t : Cursor) (i : Nat)
    (ok : sample f pl st ts scratch s = (.ok i, t)) : t = sourceAdvance s := by
  unfold sample at ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  have draw := selector_drawn_once f (bins f pl st ts (2^ts.length)) s i (by rw [ok])
  rw [ok] at draw
  exact draw

def Linked (seed : Cursor) (r : Reached (State (PlaneStorage wide))) : Prop :=
    r.initial = List.replicate limbs 0 ∧
    before.foldlM (start).gate (fresh wide (2^n)) = .ok r.input ∧
    r.updated = encode m r.initial r.first r.second ∧
    collapse f pl wide r.input m.firstTargets r.first = .ok r.projected ∧
    CircuitOrderSpec.executeChecked (start).gate after r.projected = .ok r.afterBlock ∧
    (∀ gs, after = barrier gs → ∀ i : Basis n, read (Plane.zero pl) r.afterBlock (gs.foldl (fun j g => dest g j) i) =
      read (Plane.zero pl) r.projected i) ∧
    sample f pl r.input m.firstTargets scratch seed = (.ok r.first, sourceAdvance seed) ∧
    sample f pl r.afterBlock m.secondTargets scratch (sourceAdvance seed) = (.ok r.second, r.cursor) ∧
    r.cursor = sourceAdvance (sourceAdvance seed)

theorem resumed (seed : Cursor) (r : Reached (State (PlaneStorage wide)))
    (ok : trial pairOps m after seed = .ok r) :
    Linked wide widen narrow base f scratch limbs before m after seed r := by
  obtain ⟨init, reset, h, ran, cursor, _, _, a, _, b, _, _⟩ :=
    observed_trial pairOps m after seed r ok
  have first : sample f pl r.input m.firstTargets scratch seed = (.ok r.first, cursor) := by
    simp only [prefixed, represented] at a
    split at a <;> simp_all only [Except.ok.injEq, Prod.mk.injEq, reduceCtorEq]
    exact Prod.ext (by assumption) a.2
  have second : sample f pl r.afterBlock m.secondTargets scratch cursor = (.ok r.second, r.cursor) := by
    simp only [prefixed, represented] at b
    split at b <;> simp_all only [Except.ok.injEq, Prod.mk.injEq, reduceCtorEq]
    exact Prod.ext (by assumption) b.2
  have advance := once wide widen narrow f scratch _ _ _ _ _ first
  subst cursor
  refine ⟨?_, ?_, trial_owns_key pairOps m after
    (fun _ _ _ _ e => (Except.ok.inj e).symm) _ _ ok,
    ?_, ran, ?_, first, second,
    once wide widen narrow f scratch _ _ _ _ _ second⟩
  · change (base.newWords.map fun _ => List.replicate limbs 0) = .ok r.initial at init
    cases e : base.newWords <;> simp [e, Except.map] at init
    exact init.symm
  · change ((base.newState.map fun _ => fresh wide (2^n)).bind fun s =>
      before.foldlM (start).gate s) = .ok r.input at reset
    cases e : base.newState <;> simp [e, Except.map, Except.bind] at reset
    exact reset
  · simp only [prefixed, represented] at h
    split at h <;> simp_all only [Except.ok.injEq, reduceCtorEq]

  · intro gs same i
    subst after
    exact moved (prec wide) (Plane.zero pl) base gs _ _ ran i

-- An arbitrary continuation (including more measurements) is unreachable
-- after the first rejected projection, even in the generated gate visitor.
theorem rejected_shot (gates : Slice (Command (Op G n))) (tail : List (Command (Op G n)))
    (order : gates.val = before.map .gate ++ .measure m.firstTargets m.firstBits ::
      (after.map .gate ++ tail))
    (mem : Storage Failure) (ready : Ready mem limbs cpu gates.val)
    (batch : Batch) (key : Key) (initial state : State (PlaneStorage wide)) (i : Nat) (cursor : Cursor)
    (allocated : (cpu).newWords = .ok key) (reset : (cpu).newState = .ok initial)
    (prepared : before.foldlM (cpu).gate initial = .ok state)
    (selected : sample f pl state m.firstTargets scratch batch.2 = (.ok i, cursor))
    (bad : normRejected f (selectedNorm f pl state m.firstTargets i) = true) :
    shot wide mem cpu gates batch () ⦃ out => out.1 = .Err (.inl .norm) ⦄ := by
  have shaped : ∀ k, (cpu).newWords = .ok k → Shaped limbs k := by
    intro k hk
    change (base.newWords.map fun _ => List.replicate limbs 0) = .ok k at hk
    cases e : base.newWords <;> simp [e, Except.map] at hk
    rw [← hk]
    simp [Shaped]
  apply WP.spec_mono (CpuGateResume.same_shot wide cpu shaped (fun _ _ _ => rfl)
    gates ready batch before after m.firstTargets m.firstBits tail order)
  rintro _ rfl
  unfold CpuGateResume.expected CircuitOrderSpec.executeChecked
  rw [allocated, reset]
  simp only [Bind.bind, Except.bind, prepared]
  simp [represented, selected, collapse_rejects_bad_norm f pl wide state m.firstTargets i bad,
    pack]

-- The selected norm is computed on this shot's prepared state. Even a
-- successful prefix of earlier shots cannot turn a refusal into partial counts.
theorem bad_norm (seed cursor nextCursor : Cursor) (keys : List Key) (later : Nat)
    (done : Complete cpu program [] seed keys cursor)
    (key : Key) (initial state : State (PlaneStorage wide)) (i : Nat)
    (allocated : (cpu).newWords = .ok key) (reset : (cpu).newState = .ok initial)
    (prepared : before.foldlM (cpu).gate initial = .ok state)
    (selected : sample f pl state m.firstTargets scratch cursor = (.ok i, nextCursor))
    (bad : normRejected f (selectedNorm f pl state m.firstTargets i) = true) :
    publish view (run cpu program (keys.length + (later+1)) [] seed) =
      .error (.execution, ⟨"backend_execution_failed", "runtime", none, none⟩) := by
  have stop : next cpu program cursor = .error (.inl .norm) := by
    unfold next
    rw [allocated, reset]
    simp only [Except.bind, commands_gate_block, prepared]
    exact rejected_collapse_stops_before_writer _ f pl wide scratch Sum.inl state key cursor
      m.firstTargets m.firstBits _ i nextCursor selected bad
  rw [first_failure_after_prefix done later (.inl .norm) ⟨cursor, [], Or.inl stop⟩]
  rfl

-- The first failed ordinary gate may follow any successful part of the
-- resumed block. It wins over remeasurement and every later shot.
theorem gate_error (seed cursor : Cursor) (keys : List Key) (later : Nat)
    (done : Complete cpu program [] seed keys cursor)
    (key : Key) (state projected middle : State (PlaneStorage wide)) (i : Nat) (nextCursor : Cursor)
    (allocated : (pairOps).newWords = .ok key) (prepared : (pairOps).newState = .ok state)
    (selected : (pairOps).select state m.firstTargets cursor = .ok (i,nextCursor))
    (collapsed : (pairOps).collapse state m.firstTargets i = .ok projected)
    (left right : List (Op G n)) (g : Op G n) (order : after = left ++ g :: right)
    (passed : CircuitOrderSpec.executeChecked (start).gate left projected = .ok middle)
    (why : Failure) (failed : (start).gate middle g = .error why) :
    publish view (run cpu program (keys.length + (later+1)) [] seed) = .error (view why) := by
  have block : after.foldlM (pairOps).gate projected = .error why := by
    rw [order]
    exact CircuitOrderSpec.checked_first_error _ left right g _ _ _ passed failed
  have stop : next cpu program cursor = .error why := by
    rw [prefix_next, next_uses_joint_trial]
    have write : (pairOps).write key m.firstBits i = .ok (CpuMultiTarget.keyAfter key m.firstBits i) := rfl
    simp only [trial, events, allocated, prepared, selected, collapsed, write, block,
      Bind.bind, Except.bind, Except.map]
  rw [first_failure_after_prefix done later why ⟨cursor, [], Or.inl stop⟩]
  rfl

-- The only measurements in program are this pair. Use the actual maximum
-- bin count for both estimates and the visitor, with no caller-selected seed.
local notation "binsNeeded" => max (2^m.firstTargets.length) (2^m.secondTargets.length)
local notation "batchOps" => represented (expected start limbs (fresh wide (2^n))) f pl wide binsNeeded Sum.inl

theorem public_batch (gates : Slice (Command (Op G n))) (ordered : gates.val = (program).map snapshot)
    (mem : Storage Failure) (host : UScalarTy.Usize.numBits = 64)
    (words : ∀ k, Shaped limbs k → (QulombM011.M011.payload (mem.words k)).map BitVec.toNat = k)
    (admitted : ∃ q c limit, sourceLimbCount c limit = some limbs ∧
      ∀ ts cs, Command.measure ts cs ∈ (program) →
        (mem.dest cs).val.map (·.val) = cs ∧
        CpuClassicalAdmission.validate q c Usize.numBits ts cs = .ok ())
    (resources : Resources) (reserved : reserve wide n binsNeeded limbs resources = .ok ())
    (requested : Option Cursor) (clock : Option (BitVec 128)) (pid : BitVec 32)
    (nonce : Cursor)
    (shots : Usize) (limit : shots.val < 2^64) (positive : 0 < shots.val) :
    let call := enter (reserve wide n binsNeeded limbs resources) requested clock pid nonce
        (fun cursor => Qulomb_try_each_shot.simulator.cpu.sampling.try_each_shot
          (callback (shot wide mem batchOps gates)) shots ([], cursor))
    match (SeedOrigin.initialize_rng requested clock pid nonce).1 with
    | .error .beforeEpoch =>
      call = .error (.execution, ⟨"backend_execution_failed", "runtime", none, none⟩)
    | .ok seed => ∃ task, call = .ok task ∧
      task ⦃ out => match run batchOps program shots.val [] seed with
        | .error why => publish view (CpuShotTrace.finish batchOps out) = .error (view why)
        | .ok _ => ∃ pairs final, pairs.length = shots.val ∧
            Trials (prefixed batchOps before) m after seed pairs final ∧
            (∀ r ∈ pairs, ∃ s, Linked wide widen narrow base f binsNeeded limbs before m after s r) ∧
            final = afterDraws sourceAdvance (shots.val * measurementCount program) seed ∧
            publish view (CpuShotTrace.finish batchOps out) =
              .ok (ShotHistogram.aggregate (pairs.map fun r =>
                positional (encode m r.initial r.first r.second))) ⦄ := by
  dsimp only
  rw [reserved, enter]
  cases (SeedOrigin.initialize_rng requested clock pid nonce).1
  · rename_i e; cases e; rfl
  rename_i seed
  refine ⟨_, rfl, ?_⟩
  have ready : Ready mem limbs batchOps program := by
    refine ⟨words, admitted, ?_⟩
    intro a ts s i r selected
    rw [host]
    apply sample_bound f pl a ts binsNeeded s i
    simp only [represented] at selected
    split at selected <;> simp_all only [Except.ok.injEq, Prod.mk.injEq, reduceCtorEq]
  apply WP.spec_mono (public_shots wide widen narrow start f binsNeeded Sum.inl view (2^n) limbs
    program gates ordered mem ready shots seed limit positive)
  intro out observed
  cases result : run batchOps program shots.val [] seed <;> rw [result] at observed
  · exact observed.2
  · obtain ⟨keys, final, len, done, output, cursor, published⟩ := observed
    obtain ⟨pairs, trace, same, each⟩ := counts_use_reached_pairs (prefixed batchOps before) m after
      (fun _ _ _ _ e => (Except.ok.inj e).symm) [] keys seed final
      (prefix_complete batchOps before _ done)
    refine ⟨pairs, final, by rw [← same, List.length_map] at len; exact len, trace, ?_, cursor, ?_⟩
    · clear same each published done len cursor result output
      induction trace with
      | done => simp
      | step first _ ih =>
        intro r mem
        rcases List.mem_cons.mp mem with eq | later
        · subst r; exact ⟨_, resumed wide widen narrow base f binsNeeded limbs before m after _ _ first⟩
        · exact ih r later
    rw [published, ← same, List.map_map]
    exact congrArg (fun ks => Except.ok (ShotHistogram.aggregate ks))
      (List.map_congr_left (fun r mem => congrArg positional (each r mem)))

end

theorem callback_types :
    view (.inl .outcomeWidth) = (.invalidCircuit, ⟨"invalid_input", "invalid", none, none⟩) ∧
    ∀ e ∈ [Fault.scratch, .bin, .total, .support, .norm],
      view (.inl e) = (.execution, ⟨"backend_execution_failed", "runtime", none, none⟩) := by
  refine ⟨rfl, ?_⟩
  intro e h
  cases e <;> simp [view, publicFault, GpuShotPublication.publicError,
    ActualGpuShotPublication.publicCodes] at *

#print axioms gate_error
#print axioms rejected_shot
#print axioms bad_norm
#print axioms callback_types
#print axioms preflight
#print axioms overflow_first
#print axioms stored_overflow
#print axioms sixty
#print axioms no_shot
#print axioms public_batch
#print axioms resumed
end CpuResume
