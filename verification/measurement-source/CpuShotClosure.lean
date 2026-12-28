import CpuRemeasure
import CpuClassicalAdmission
import GateOrder

namespace CpuShotClosure
open Aeneas Aeneas.Std CpuShotTrace CpuMeasurementCallback CpuCollapseSurvivor
open CpuMultiTarget (keyAfter)
open QulombM011.M011 (payload)

abbrev Frame (A : Type) := State A × Key × Cursor
abbrev Status (E : Type) := core.result.Result Unit E

-- The private frame on Err is unobserved. No rollback law is used.
def pack (old : S) : Except E S → Status E × S
  | .ok s => (.Ok (), s)
  | .error e => (.Err e, old)

-- The specification uses the same selected index in the projection and
-- the positional bit assignment, independently of the extracted operand.
def leaf (ops : Ops G (State A) E) (s : Frame A) :
    Command G → Status E × Frame A
  | .gate g => pack s ((ops.gate s.1 g).map fun a => (a, s.2))
  | .measure ts cs => pack s <|
      (ops.select s.1 ts s.2.2).bind fun (i, rng) =>
        (ops.collapse s.1 ts i).map fun a => (a, keyAfter s.2.1 cs i, rng)

-- Independent expected writes use bit j of the selected index at cs[j].
def expected (base : Ops G (State A) E) (limbs : Nat) (zero : State A) :=
  { base with newWords := base.newWords.map fun _ => List.replicate limbs 0
              newState := base.newState.map fun _ => zero
              write := fun key cs i => .ok (keyAfter key cs i) }

def Shaped (limbs : Nat) (k : Key) := k.length = limbs ∧ ∀ w ∈ k, w < 2^64

-- Machine representations at the slice boundary, not a writer result.
structure Storage (E : Type) where
  words : Key → Slice U64
  dest : List Nat → Slice Usize
  fault : QulombM011.error.CoreError → E

structure Ready (mem : Storage E) (limbs : Nat) (ops : Ops G (State A) E)
    (gates : List (Command G)) : Prop where
  words : ∀ k, Shaped limbs k → (payload (mem.words k)).map BitVec.toNat = k
  admitted : ∃ q c limit, sourceLimbCount c limit = some limbs ∧
    ∀ ts cs, Command.measure ts cs ∈ gates →
      (mem.dest cs).val.map (·.val) = cs ∧
      CpuClassicalAdmission.validate q c Usize.numBits ts cs = .ok ()
  index : ∀ a ts seed i r, ops.select a ts seed = .ok (i,r) → i < 2^UScalarTy.Usize.numBits

def machineIndex (i : Nat) : Usize := ⟨BitVec.ofNat _ i⟩

def invoke (wide : Bool) (mem : Storage E) (ops : Ops G (State A) E)
    (s : Frame A) (cmd : Command G) : Result (Status E × Frame A) := do
  match cmd with
  | .gate g => pure (pack s ((ops.gate s.1 g).map fun a => (a, s.2)))
  | .measure ts cs =>
    match ops.select s.1 ts s.2.2 with
    | .error e => pure (.Err e, s)
    | .ok (i, r) =>
      match ops.collapse s.1 ts i with
      | .error e => pure (.Err e, s)
      | .ok a =>
        let (tag, words) ← QulombM011.simulator.cpu.measurement.write_measurement_outcome
          (mem.words s.2.1) (mem.dest cs) (machineIndex (writerInput wide i))
        match tag with
        | .Err e => pure (.Err (mem.fault e), s)
        | .Ok () => pure (.Ok (), a, (payload words).map BitVec.toNat, r)

private theorem shaped_write (k cs : List Nat) (i limbs : Nat) (h : Shaped limbs k) :
    Shaped limbs (keyAfter k cs i) := by
  refine ⟨(CpuMultiTarget.keyAfter_length ..).trans h.1, ?_⟩
  intro w mem
  obtain ⟨word, _, rfl⟩ := List.mem_map.mp mem
  exact word.isLt

theorem reached_writer (wide : Bool) {mem : Storage E} {ops : Ops G (State A) E}
    {gates : List (Command G)} {limbs : Nat} (ready : Ready mem limbs ops gates)
    (s : Frame A) (cmd : Command G) (init : Shaped limbs s.2.1) (member : cmd ∈ gates) :
    invoke wide mem ops s cmd ⦃ out => out = leaf ops s cmd ∧
      (out.1 = .Ok () → Shaped limbs out.2.2.1) ⦄ := by
  obtain ⟨a,k,rng⟩ := s
  change Shaped limbs k at init
  cases cmd with
  | gate g =>
    cases step : ops.gate a g <;>
      simp [invoke, leaf, step, pack, Except.map] <;> apply (WP.spec_ok _).2 <;> simp [init]
  | measure ts cs =>
    rcases draw : ops.select a ts rng with e | ⟨i,r⟩
    · simp [invoke, leaf, draw, pack, Except.bind]; apply (WP.spec_ok _).2; simp
    cases project : ops.collapse a ts i with
    | error e =>
      simp [invoke, leaf, draw, project, pack, Except.bind, Except.map]
      apply (WP.spec_ok _).2
      simp
    | ok b =>
      obtain ⟨q,c,limit,sized,admitted⟩ := ready.admitted
      obtain ⟨ordered,valid⟩ := admitted ts cs member
      have words := ready.words k init
      have len := congrArg List.length words
      simp only [payload, List.length_map, init.1] at len
      let arg := machineIndex (writerInput wide i)
      have fits := CpuClassicalAdmission.writer_fits q c limit _ ts (mem.dest cs, arg)
        (by simpa only [ordered] using valid) (sized.trans (congrArg some len.symm))
      simp only [invoke, draw, project]
      apply WP.spec_bind (CpuMultiTarget.generated_write_key _ _ arg fits.1 fits.2)
      rintro ⟨tag, out⟩ ⟨ok, written⟩
      change tag = .Ok () at ok
      subst tag
      have small : (machineIndex i).val = i := Nat.mod_eq_of_lt (ready.index _ _ _ _ _ draw)
      apply (WP.spec_ok _).2
      simp only [words, ordered] at written
      change (payload out).map BitVec.toNat = keyAfter k cs arg.val at written
      cases wide <;>
        simp [leaf, draw, project, pack, Except.bind, Except.map, written, arg,
          writerInput, small, shaped_write k cs i limbs init]

def result : Status E × Frame A → Except E (Key × Cursor)
  | (.Ok (), s) => .ok s.2
  | (.Err e, _) => .error e

theorem visit_commands (ops : Ops G (State A) E)
    (writes : ∀ k cs i, ops.write k cs i = .ok (keyAfter k cs i))
    (gates : List (Command G)) (s : Frame A) :
    result (GateOrder.visit (leaf ops) s gates) = commands ops s.1 s.2.1 s.2.2 gates := by
  induction gates generalizing s with
  | nil => rfl
  | cons cmd rest ih =>
    obtain ⟨a,k,rng⟩ := s
    cases cmd with
    | gate g =>
      cases step : ops.gate a g <;>
        simp [GateOrder.visit, leaf, commands, step, Except.bind, Except.map, pack, ih]
      rfl
    | measure ts cs =>
      rcases draw : ops.select a ts rng with e | ⟨i,cursor⟩
      · simp [GateOrder.visit, leaf, commands, draw, Except.bind, pack, result]
      cases project : ops.collapse a ts i <;>
        simp [GateOrder.visit, leaf, commands, draw, project, Except.bind, Except.map, pack,
          ih, writes]
      rfl

def callback (op : S → T → Result (Status E × S)) : core.ops.function.FnMut S T (Status E) :=
  ⟨⟨fun s t => do let (tag, _) ← op s t; pure tag⟩, op⟩

def commit (ops : Ops G (State A) E) (s : Batch) (out : Status E × Frame A) :=
  pack s ((result out).bind fun (key, cursor) =>
    (ops.commit s.1 key).map fun _ => (ShotHistogram.record key s.1, cursor))

def shot (wide : Bool) (mem : Storage E) (ops : Ops G (State A) E) (gates : Slice (Command G))
    (s : Batch) (_ : Unit) : Result (Status E × Batch) := do
  match ops.newWords with
  | .error e => pure (.Err e, s)
  | .ok k =>
    match ops.newState with
    | .error e => pure (.Err e, s)
    | .ok a =>
      let out ← GateLoop.simulator.cpu.sequence.try_gates
        (callback (invoke wide mem ops)) gates (a,k,s.2)
      pure (commit ops s out)

theorem shot_exact (wide : Bool) {mem : Storage E} {limbs : Nat} (ops : Ops G (State A) E)
    (initial : ∀ k, ops.newWords = .ok k → Shaped limbs k)
    (writes : ∀ k cs i, ops.write k cs i = .ok (keyAfter k cs i))
    (gates : Slice (Command G)) (ready : Ready mem limbs ops gates.val) (s : Batch) :
    shot wide mem ops gates s () ⦃ out => out = pack s (oneShot ops gates.val s) ⦄ := by
  unfold shot oneShot next
  cases words : ops.newWords with
  | error e => exact (WP.spec_ok _).2 rfl
  | ok k =>
    cases state : ops.newState with
    | error e => exact (WP.spec_ok _).2 rfl
    | ok a =>
      have loop := GateOrder.generated_gate_loop (callback (invoke wide mem ops)) (leaf ops)
        gates (a,k,s.2) 0#usize (by simp) (fun st => Shaped limbs st.2.1)
        (initial k words) (reached_writer wide ready)
      simp at loop
      apply WP.spec_bind loop
      rintro _ rfl
      apply (WP.spec_ok _).2
      unfold commit
      rw [visit_commands ops writes]
      rfl

theorem repeat_exact (wide : Bool) {mem : Storage E} {limbs : Nat} (ops : Ops G (State A) E)
    (initial : ∀ k, ops.newWords = .ok k → Shaped limbs k)
    (writes : ∀ k cs i, ops.write k cs i = .ok (keyAfter k cs i))
    (gates : Slice (Command G)) (ready : Ready mem limbs ops gates.val) (shots : Usize) (seed : Cursor) :
    Qulomb_try_each_shot.simulator.cpu.sampling.try_each_shot
      (callback (shot wide mem ops gates)) shots ([], seed)
      ⦃ out => CpuShotTrace.finish ops out = run ops gates.val shots.val [] seed ∧
        out = ActualRepeat.replay (fun s => pack s (oneShot ops gates.val s)) shots.val ([],seed) ⦄ := by
  let behavior := fun s => pack s (oneShot ops gates.val s)
  have exactStep : ∀ s, (callback (shot wide mem ops gates)).call_mut s ()
      ⦃ out => out = behavior s ⦄ := shot_exact wide ops initial writes gates ready
  unfold Qulomb_try_each_shot.simulator.cpu.sampling.try_each_shot
  apply WP.spec_mono (ActualRepeat.repeat_source_loop _ behavior exactStep shots 0#usize
    ([], seed) (by simp))
  rintro _ rfl
  refine ⟨?_, rfl⟩
  apply finish_replay ops gates.val behavior
  intro s
  unfold behavior
  cases oneShot ops gates.val s <;> rfl

private theorem replay_complete {ops : Ops G (State A) E} {gates : List (Command G)}
    {rows : Rows} {seed final : Cursor} {keys : List Key}
    (trace : Complete ops gates rows seed keys final) :
    ActualRepeat.replay (fun s => pack s (oneShot ops gates s)) keys.length (rows,seed) =
      (.Ok (), keys.foldl (fun acc k => ShotHistogram.record k acc) rows, final) := by
  induction trace with
  | done => rfl
  | step first committed _ ih =>
    simpa [ActualRepeat.replay, oneShot, first, committed, Except.bind, Except.map, pack] using ih

private theorem shape (ops : Ops G (State A) E) (limbs : Nat)
    (writes : ∀ k cs i, ops.write k cs i = .ok (keyAfter k cs i))
    (gates : List (Command G)) (a : State A) (k : Key) (seed : Cursor)
    (key : Key) (cursor : Cursor) (init : Shaped limbs k)
    (ok : commands ops a k seed gates = .ok (key, cursor)) : Shaped limbs key := by
  induction gates generalizing a k seed with
  | nil => cases ok; exact init
  | cons cmd rest ih =>
    cases cmd with
    | gate g =>
      cases step : ops.gate a g with
      | error e => simp [commands, step, Except.bind] at ok
      | ok b => exact ih b k seed init (by simpa [commands, step, Except.bind] using ok)
    | measure ts cs =>
      rcases draw : ops.select a ts seed with e | ⟨i,r⟩
      · simp [commands, draw, Except.bind] at ok
      cases project : ops.collapse a ts i with
      | error e => simp [commands, draw, project, Except.bind] at ok
      | ok b =>
        apply ih b (keyAfter k cs i) r
        · exact shaped_write k cs i limbs init
        · simpa [commands, draw, project, writes, Except.bind] using ok

private theorem advances (base : Ops G (State A) E) (f : Binary64) (plane : Plane A)
    (wide : Bool) (scratch : Nat) (err : Fault → E) (a : State A) (ts : List Nat)
    (seed : Cursor) (i : Nat) (r : Cursor)
    (ok : (represented base f plane wide scratch err).select a ts seed = .ok (i,r)) :
    r = sourceAdvance seed := by
  simp only [represented] at ok
  split at ok
  · rename_i j selected
    cases ok
    unfold sample at selected ⊢
    split at selected <;> simp_all only [↓reduceIte] <;> try contradiction
    split at selected <;> simp_all only [↓reduceIte] <;> try contradiction
    exact selector_drawn_once f _ seed _ selected
  · contradiction

def fresh (wide : Bool) (len : Nat) : State (PlaneStorage wide) :=
  match wide with
  | false => (List.range len).map fun i => (i, if i = initial32.1 then 0x3f800000#32 else 0#32, 0#32)
  | true => (List.range len).map fun i => (i, if i = initial64.1 then one else 0#64, 0#64)

def snapshot : Command G → Command G
  | .gate g => .gate g
  | .measure ts cs =>
    let (q,c) := sourceSnapshot ts cs
    let (q',c') := sourceSnapshot q c
    .measure q' c'

theorem public_shots (wide : Bool) (widen : BitVec 32 → Word) (narrow : Word → BitVec 32)
    (base : Ops G (State (PlaneStorage wide)) E) (f : Binary64) (scratch : Nat)
    (err : Fault → E) (tag : E → P) (len limbs : Nat)
    (accepted : List (Command G)) (gates : Slice (Command G))
    (ordered : gates.val = accepted.map snapshot)
    (mem : Storage E)
    (ready : Ready mem limbs (represented (expected base limbs (fresh wide len)) f
      (measuredPlane wide widen narrow) wide scratch err) accepted)
    (shots : Usize) (seed : Cursor) (limit : shots.val < 2^64) (_positive : 0 < shots.val) :
    let ops := represented (expected base limbs (fresh wide len)) f
      (measuredPlane wide widen narrow) wide scratch err
    Qulomb_try_each_shot.simulator.cpu.sampling.try_each_shot
      (callback (shot wide mem ops gates)) shots ([], seed)
      ⦃ out => match run ops accepted shots.val [] seed with
        | .error why => CpuShotTrace.finish ops out = .error why ∧
            publish tag (CpuShotTrace.finish ops out) = .error (tag why)
        | .ok _ => ∃ keys final, keys.length = shots.val ∧
            Complete ops accepted [] seed keys final ∧
            out = (.Ok (), ShotHistogram.aggregate keys, final) ∧
            final = afterDraws sourceAdvance (shots.val * measurementCount accepted) seed ∧
            publish tag (CpuShotTrace.finish ops out) =
              .ok (ShotHistogram.aggregate (keys.map positional)) ⦄ := by
  intro ops
  have same : gates.val = accepted := by
    rw [ordered]
    have ident : @snapshot G = id := by funext cmd; cases cmd <;> rfl
    rw [ident, List.map_id]
  have writes : ∀ k cs i, ops.write k cs i = .ok (keyAfter k cs i) := by intros; rfl
  have initial : ∀ k, ops.newWords = .ok k → Shaped limbs k := by
    intro k hk
    change (base.newWords.map fun _ => List.replicate limbs 0) = .ok k at hk
    cases h : base.newWords <;> simp [h, Except.map] at hk
    subst k
    simp [Shaped]
  apply WP.spec_mono (repeat_exact wide ops initial writes gates (by rw [same]; exact ready) shots seed)
  rintro out ⟨driven, replay⟩
  rw [same] at driven replay
  rw [driven]
  cases ran : run ops accepted shots.val [] seed with
  | error e => exact ⟨rfl,rfl⟩
  | ok native =>
    have sized : ∀ r k t, next ops accepted r = .ok (k,t) → Shaped limbs k := by
      intro r k t ok
      unfold next at ok
      cases w : ops.newWords with
      | error e => simp [w, Except.bind] at ok
      | ok start =>
        cases z : ops.newState with
        | error e => simp [w, z, Except.bind] at ok
        | ok a =>
          exact shape ops limbs writes accepted a start r k t (initial start w)
            (by simpa [w, z, Except.bind] using ok)
    obtain ⟨keys, final, length, trace, counts⟩ :=
      represented_success_publishes_counts (expected base limbs (fresh wide len)) f
        (measuredPlane wide widen narrow) wide scratch err tag accepted seed shots.val limbs
        native limit sized ran
    have actual := replay_complete trace
    rw [length] at actual
    refine ⟨keys, final, length, trace, replay.trans actual, ?_, counts⟩
    rw [← length]
    exact trace_carries_seed trace (advances _ _ _ _ _ _)

end CpuShotClosure
