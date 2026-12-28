import CpuMeasurementCallback
import CpuMultiTarget
import JointMeasurement
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace CpuJointMeasurement
open CpuShotTrace CpuMultiTarget

structure PairLayout where
  firstTargets : List Nat
  firstBits : List Nat
  secondTargets : List Nat
  secondBits : List Nat

def circuit (m : PairLayout) (block : List G) : List (Command G) :=
  [.measure m.firstTargets m.firstBits] ++ block.map .gate ++
    [.measure m.secondTargets m.secondBits]

def encode (m : PairLayout) (start : Key) (a b : Nat) : Key :=
  keyAfter (keyAfter start m.firstBits a) m.secondBits b

structure Reached (A : Type) where
  first : Nat
  second : Nat
  initial : Key
  updated : Key
  cursor : Cursor
  input : A
  projected : A
  afterBlock : A

def Reached.erase (r : Reached A) : Key × Cursor := (r.updated, r.cursor)

-- Do not supply two independently sampled marginals or a normalized final
-- block output. The block consumes the first represented collapse, and its
-- returned pair drives the second selection with the already advanced seed.
def events (ops : Ops G A E) (m : PairLayout) (block : List G)
    (state : A) (start : Key) (seed : Cursor) : Except E (Reached A) := do
  let (a, afterA) ← ops.select state m.firstTargets seed
  let projected ← ops.collapse state m.firstTargets a
  let written ← ops.write start m.firstBits a
  let nextState ← block.foldlM ops.gate projected
  let (b, afterB) ← ops.select nextState m.secondTargets afterA
  let _ ← ops.collapse nextState m.secondTargets b
  let updated ← ops.write written m.secondBits b
  pure ⟨a, b, start, updated, afterB, state, projected, nextState⟩

def trial (ops : Ops G A E) (m : PairLayout) (block : List G) (seed : Cursor) :
    Except E (Reached A) :=
  ops.newWords.bind fun start => ops.newState.bind fun state =>
    events ops m block state start seed

theorem commands_gate_block (ops : Ops G A E) (block : List G)
    (state : A) (key : Key) (seed : Cursor) (rest : List (Command G)) :
    commands ops state key seed (block.map .gate ++ rest) =
      (block.foldlM ops.gate state).bind fun after => commands ops after key seed rest := by
  induction block generalizing state with
  | nil => rfl
  | cons gate block ih =>
    cases h : ops.gate state gate <;>
      simp [List.foldlM_cons, commands, h, ih, Except.bind, Bind.bind]

theorem next_uses_joint_trial (ops : Ops G A E) (m : PairLayout) (block : List G)
    (seed : Cursor) :
    next ops (circuit m block) seed = (trial ops m block seed).map Reached.erase := by
  simp only [next, trial]
  cases ops.newWords with
  | error e => rfl
  | ok start =>
    cases ops.newState with
    | error e => rfl
    | ok state =>
      cases selected : ops.select state m.firstTargets seed with
      | error e => simp [circuit, commands, events, selected, Except.bind, Bind.bind, Except.map]
      | ok chosen =>
        obtain ⟨a, afterA⟩ := chosen
        cases collapse : ops.collapse state m.firstTargets a with
        | error e => simp [circuit, commands, events, selected, collapse, Except.bind, Bind.bind, Except.map]
        | ok projected =>
          cases written : ops.write start m.firstBits a with
          | error e => simp [circuit, commands, events, selected, collapse,
              written, Except.bind, Bind.bind, Except.map]
          | ok key =>
            simp only [circuit, List.cons_append, List.nil_append, commands,
              selected, collapse, written, Except.bind, events, Bind.bind]
            rw [commands_gate_block]
            cases gate : block.foldlM ops.gate projected with
            | error e => rfl
            | ok changed =>
              simp only [Except.bind, commands]
              cases second : ops.select changed m.secondTargets afterA with
              | error e => simp [Except.map]
              | ok chosen =>
                obtain ⟨b, afterB⟩ := chosen
                cases collapsed : ops.collapse changed m.secondTargets b with
                | error e => simp [collapsed, Except.map]
                | ok final =>
                  cases updated : ops.write key m.secondBits b with
                  | error e => simp [collapsed, updated, Except.map]
                  | ok _ => simp [collapsed, updated, Except.map, Reached.erase, Pure.pure, Except.pure]

-- Writer correspondence is needed only on successful reachable writes;
-- resource failures and earlier admission are not assumed to disappear.
def Writes (ops : Ops G A E) : Prop :=
  ∀ prior bits picked out, ops.write prior bits picked = .ok out → out = keyAfter prior bits picked

theorem observed_trial (ops : Ops G A E) (m : PairLayout) (block : List G)
    (seed : Cursor) (r : Reached A) (done : trial ops m block seed = .ok r) :
    ops.newWords = .ok r.initial ∧ ops.newState = .ok r.input ∧
    ops.collapse r.input m.firstTargets r.first = .ok r.projected ∧
    block.foldlM ops.gate r.projected = .ok r.afterBlock ∧
    ∃ cursor words final,
      ops.select r.input m.firstTargets seed = .ok (r.first, cursor) ∧
      ops.write r.initial m.firstBits r.first = .ok words ∧
      ops.select r.afterBlock m.secondTargets cursor = .ok (r.second, r.cursor) ∧
      ops.collapse r.afterBlock m.secondTargets r.second = .ok final ∧
      ops.write words m.secondBits r.second = .ok r.updated := by
  unfold trial at done
  cases words : ops.newWords <;> simp only [words, Except.bind, reduceCtorEq] at done
  rename_i start
  cases initialized : ops.newState <;> simp only [initialized, reduceCtorEq] at done
  rename_i state
  unfold events at done
  cases selected : ops.select state m.firstTargets seed <;>
    simp only [selected, Bind.bind, Except.bind, reduceCtorEq] at done
  rename_i chosen
  obtain ⟨a, afterA⟩ := chosen
  cases collapse : ops.collapse state m.firstTargets a <;> simp only [collapse, reduceCtorEq] at done
  rename_i projected
  cases written : ops.write start m.firstBits a <;> simp only [written, reduceCtorEq] at done
  rename_i key
  cases gate : block.foldlM ops.gate projected <;> simp only [gate, reduceCtorEq] at done
  rename_i changed
  cases second : ops.select changed m.secondTargets afterA <;> simp only [second, reduceCtorEq] at done
  rename_i chosen
  obtain ⟨b, afterB⟩ := chosen
  cases collapsed : ops.collapse changed m.secondTargets b <;> simp only [collapsed, reduceCtorEq] at done
  rename_i final
  cases updated : ops.write key m.secondBits b <;> simp only [updated, Pure.pure, reduceCtorEq] at done
  cases done
  exact ⟨rfl, rfl, collapse, gate,
    afterA, key, final, selected, written, second, collapsed, updated⟩

theorem trial_owns_key (ops : Ops G A E) (m : PairLayout) (block : List G)
    (writer : Writes ops) (seed : Cursor) (r : Reached A)
    (done : trial ops m block seed = .ok r) :
    r.updated = encode m r.initial r.first r.second := by
  obtain ⟨_, _, _, _, _, words, _, _, written, _, _, updated⟩ :=
    observed_trial ops m block seed r done
  unfold encode
  rw [← writer _ _ _ _ written]
  exact writer _ _ _ _ updated

-- The batch observes pairs of selections from the same shot(s) and exactly
-- the underlying successful cursor/commit trace. Private prefix rows are
-- not published if some reached event or batch stage fails.
inductive Trials (ops : Ops G A E) (m : PairLayout) (block : List G) :
    Cursor → List (Reached A) → Cursor → Prop
  | done : Trials ops m block seed [] seed
  | step (first : trial ops m block seed = .ok row)
      (rest : Trials ops m block row.cursor rows final) :
      Trials ops m block seed (row :: rows) final

theorem counts_use_reached_pairs (ops : Ops G A E) (m : PairLayout) (block : List G)
    (writer : Writes ops) (rows : Rows) (keys : List Key) (seed final : Cursor)
    (exec : Complete ops (circuit m block) rows seed keys final) :
    ∃ pairs : List (Reached A), Trials ops m block seed pairs final ∧
      pairs.map Reached.updated = keys ∧ ∀ r ∈ pairs, r.updated = encode m r.initial r.first r.second := by
  induction exec with
  | done => exact ⟨[], .done, rfl, by simp⟩
  | @step rng key rng' rs rest _ first commit more ih =>
    rw [next_uses_joint_trial] at first
    cases pair : trial ops m block rng with
    | error e => simp [pair, Except.map] at first
    | ok reached =>
      obtain ⟨pairs, actual, keys, each⟩ := ih
      have same := Except.ok.inj (show (Except.ok reached.erase : Except E _) = .ok (key,rng') by
        simpa [pair, Except.map] using first)
      have keyMatches : reached.updated = key := congrArg Prod.fst same
      have cursorMatches : reached.cursor = rng' := congrArg Prod.snd same
      refine ⟨reached :: pairs, .step pair (cursorMatches ▸ actual), ?_, ?_⟩
      · simp only [List.map_cons, keyMatches, keys]
      · intro r mem
        rcases List.mem_cons.mp mem with rfl | later
        · exact trial_owns_key ops m block writer rng r pair
        · exact each r later

theorem public_reached_joint_histogram
    (ops : Ops G A E) (m : PairLayout) (block : List G)
    (writer : Writes ops) (keys : List Key) (seed final : Cursor)
    (trace : Complete ops (circuit m block) [] seed keys final)
    (validate : ops.validate (ShotHistogram.aggregate keys) = .ok ())
    (width : Nat) (shape : ∀ k ∈ keys, k.length = width ∧ ∀ limb ∈ k, limb < 2^64) :
    ∃ pairs : List (Reached A), Trials ops m block seed pairs final ∧
      pairs.map Reached.updated = keys ∧ (run ops (circuit m block) keys.length [] seed).map (List.map ActualHistogram.encodeRow) =
      .ok (ShotHistogram.aggregate (pairs.map fun r =>
        sourceKey 0 0 (encode m r.initial r.first r.second))) := by
  obtain ⟨pairs, actual, same, each⟩ := counts_use_reached_pairs ops m block writer [] keys seed final trace
  have order : (keys.map (sourceKey 0 0)) =
      pairs.map (fun r => sourceKey 0 0 (encode m r.initial r.first r.second)) := by
    rw [← same, List.map_map]
    exact List.map_congr_left (by intro r mem; simp [each r mem])
  exact ⟨pairs, actual, same, (public_counts_of_trace trace validate width shape).trans (by rw [order])⟩

theorem public_stops_at_first_joint_error (ops : Ops G A E) (m : PairLayout) (block : List G)
    (keys : List Key) (seed final : Cursor) (remaining : Nat) (e : E)
    (trace : Complete ops (circuit m block) [] seed keys final)
    (stopped : trial ops m block final = .error e) :
    (run ops (circuit m block) (keys.length + (remaining+1)) [] seed).map
      (List.map ActualHistogram.encodeRow) = .error e := by
  rw [first_failure_after_prefix trace remaining e
    ⟨final, [], .inl (by rw [next_uses_joint_trial, stopped]; rfl)⟩]
  rfl

open JointMeasurement in
theorem ideal_joint_uses_public_key
    (m : PairLayout) (initial : Key) (basis : List Nat) (u : JointMeasurement.State → JointMeasurement.State)
    (v : JointMeasurement.State) (scaleFor : Nat → Rat)
    (linearScale : ∀ c w, u (scale c w) = scale c (u w))
    (pairs : List (Nat × Nat))
    (normalized : ∀ a b, (a,b) ∈ pairs → (scaleFor a)*(scaleFor a) *
      normOn basis (project (fun i => Measurement.pack i m.firstTargets == a) v) = 1)
    (key : Nat) :
    keyMass pairs (fun a b => sourceKey 0 0 (encode m initial a b)) (fun a b =>
      normOn basis (project (fun i => Measurement.pack i m.firstTargets == a) v) *
        normOn basis (project (fun i => Measurement.pack i m.secondTargets == b)
          (u (scale (scaleFor a) (project (fun i => Measurement.pack i m.firstTargets == a) v))))) key =
    keyMass pairs (fun a b => sourceKey 0 0 (encode m initial a b)) (fun a b =>
      joint basis (fun i => Measurement.pack i m.firstTargets == a)
        (fun i => Measurement.pack i m.secondTargets == b) u v) key :=
  joint_key basis (fun a i => Measurement.pack i m.firstTargets == a)
    (fun b i => Measurement.pack i m.secondTargets == b) u v scaleFor linearScale
    pairs normalized (fun a b => sourceKey 0 0 (encode m initial a b)) key

open JointMeasurement in
example
    (m : PairLayout) (initial : Key) (basis : List Nat) (u : JointMeasurement.State → JointMeasurement.State)
    (v : JointMeasurement.State) (scaleFor : Nat → Rat)
    (linearScale : ∀ c w, u (scale c w) = scale c (u w))
    (pairs : List (Nat × Nat))
    (normalized : ∀ a b, (a,b) ∈ pairs → (scaleFor a)*(scaleFor a) *
      normOn basis (project (fun i => Measurement.pack i m.firstTargets == a) v) = 1)
    (key : Nat) :
    keyMass pairs (fun a b => sourceKey 0 0 (encode m initial a b)) (fun a b =>
      normOn basis (project (fun i => Measurement.pack i m.firstTargets == a) v) *
        normOn basis (project (fun i => Measurement.pack i m.secondTargets == b)
          (u (scale (scaleFor a) (project (fun i => Measurement.pack i m.firstTargets == a) v))))) key =
    keyMass pairs (fun a b => sourceKey 0 0 (encode m initial a b)) (fun a b =>
      joint basis (fun i => Measurement.pack i m.firstTargets == a)
        (fun i => Measurement.pack i m.secondTargets == b) u v) key :=
  ideal_joint_uses_public_key m initial basis u v scaleFor linearScale pairs normalized key

-- The normal gate consumes the same chronological pairs, positions and
-- original error. In particular this cannot be replaced by an existential
-- histogram with the same total, or a new unrelated reported error.
example (base : Ops G (CpuMeasurementCallback.State A) E)
    (f : CpuMeasurementCallback.Binary64) (plane : CpuMeasurementCallback.Plane A)
    (wide : Bool) (scratch : Nat) (fault : CpuMeasurementCallback.Fault → E)
    (m : PairLayout) (block : List G) (keys : List Key) (seed final : Cursor)
    (remaining : Nat) (e : E) (width : Nat)
    (writer : Writes (CpuMeasurementCallback.represented base f plane wide scratch fault))
    (trace : Complete (CpuMeasurementCallback.represented base f plane wide scratch fault)
      (circuit m block) [] seed keys final)
    (shape : ∀ k ∈ keys, k.length = width ∧ ∀ limb ∈ k, limb < 2^64)
    (valid : (CpuMeasurementCallback.represented base f plane wide scratch fault).validate
      (ShotHistogram.aggregate keys) = .ok ()) :
    let ops := CpuMeasurementCallback.represented base f plane wide scratch fault
    (∃ pairs : List (Reached (CpuMeasurementCallback.State A)), Trials ops m block seed pairs final ∧
      pairs.map Reached.updated = keys ∧ (run ops (circuit m block) keys.length [] seed).map
        (List.map ActualHistogram.encodeRow) = .ok (ShotHistogram.aggregate (pairs.map fun r =>
          sourceKey 0 0 (encode m r.initial r.first r.second)))) ∧
    (trial ops m block final = .error e →
      (run ops (circuit m block) (keys.length + (remaining+1)) [] seed).map
        (List.map ActualHistogram.encodeRow) = .error e) :=
  ⟨public_reached_joint_histogram _ m block writer keys seed final trace valid width shape,
    public_stops_at_first_joint_error _ m block keys seed final remaining e trace⟩

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for checked in [``next_uses_joint_trial, ``observed_trial, ``public_reached_joint_histogram,
      ``public_stops_at_first_joint_error, ``ideal_joint_uses_public_key] do
    let extra := (← Lean.collectAxioms checked).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected joint-measurement axiom in {checked}: {extra.toList}"

end CpuJointMeasurement
