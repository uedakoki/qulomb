import ActualHistogram

namespace CpuShotTrace
open ShotHistogram Aeneas Aeneas.Std

abbrev Key := List Nat
abbrev Rows := List (Key × Nat)
abbrev Cursor := BitVec 64

inductive Phase where
  | seed | repeat | validate | publish
  | reserveWords | zeroWords | zeroState | visit | count
  | gate | select | collapse | write
  | compareKey | reserveRow | checkRow | appendRow
  deriving DecidableEq

-- INSERT_ACTUAL_CPU_PHASES

theorem source_handoffs :
    requestPhases = [.seed, .repeat, .validate, .publish] ∧
    shot32Phases = [.reserveWords, .zeroWords, .zeroState, .visit, .count] ∧
    shot64Phases = [.reserveWords, .zeroWords, .zeroState, .visit, .count] ∧
    measure32Phases = [.select, .collapse, .write] ∧
    measure64Phases = [.select, .collapse, .write] ∧
    gatePhases = [.gate, .gate] ∧
    sparsePhases = [.compareKey, .reserveRow, .checkRow, .appendRow] := by decide

-- Successful allocation/resize provides both same-length planes. These
-- entries describe the stored values, not a proof of physical allocation.
def initialCell (layout : Nat × Nat × Nat) (len i : Nat) : Option (Nat × Nat) :=
  if i < len then some (if i = layout.1 then layout.2.1 else layout.2.2, layout.2.2)
  else none

theorem source_starts_at_zero_basis (len i : Nat) :
    initialCell initial32 len i =
      (if i < len then some (if i = 0 then 1 else 0, 0) else none) ∧
    initialCell initial64 len i =
      (if i < len then some (if i = 0 then 1 else 0, 0) else none) := ⟨rfl, rfl⟩

inductive Command (G : Type) where
  | gate (g : G)
  | measure (targets cbits : List Nat)

-- Gate/branch arithmetic is supplied by the existing local proofs on their
-- stated domains. Allocation/validation can fail; it is not a success stub.
structure Ops (G A E : Type) where
  newWords : Except E Key
  newState : Except E A
  gate : A → G → Except E A
  select : A → List Nat → Cursor → Except E (Nat × Cursor)
  collapse : A → List Nat → Nat → Except E A
  write : Key → List Nat → Nat → Except E Key
  commit : Rows → Key → Except E Unit
  validate : Rows → Except E Unit

def commands (ops : Ops G A E) (a : A) (key : Key) (rng : Cursor) :
    List (Command G) → Except E (Key × Cursor)
  | [] => .ok (key, rng)
  | .gate g :: rest => (ops.gate a g).bind fun a' => commands ops a' key rng rest
  | .measure targets cbits :: rest =>
    (ops.select a targets rng).bind fun (chosen, rng') =>
      (ops.collapse a targets chosen).bind fun a' =>
        (ops.write key cbits chosen).bind fun key' => commands ops a' key' rng' rest

def next (ops : Ops G A E) (gates : List (Command G)) (rng : Cursor) :
    Except E (Key × Cursor) :=
  ops.newWords.bind fun key => ops.newState.bind fun state => commands ops state key rng gates

def run (ops : Ops G A E) (gates : List (Command G)) :
    Nat → Rows → Cursor → Except E Rows
  | 0, rows, _ => (ops.validate rows).map fun _ => rows
  | n+1, rows, rng =>
    (next ops gates rng).bind fun (key, nextCursor) =>
      (ops.commit rows key).bind fun _ => run ops gates n (record key rows) nextCursor

-- A semantic successful prefix consists of keys and their actual cursor
-- handoffs, not independently reseeded shots or a fixed list of draw values.
inductive Complete (ops : Ops G A E) (gates : List (Command G)) :
    Rows → Cursor → List Key → Cursor → Prop
  | done : Complete ops gates rows rng [] rng
  | step (first : next ops gates rng = .ok (key, rng'))
      (commit : ops.commit rows key = .ok ())
      (rest : Complete ops gates (record key rows) rng' keys final) :
      Complete ops gates rows rng (key :: keys) final

theorem run_of_complete {ops : Ops G A E} {gates : List (Command G)}
    {rows : Rows} {rng final : Cursor} {keys : List Key}
    (exec : Complete ops gates rows rng keys final) :
    run ops gates keys.length rows rng =
      (let result := keys.foldl (fun acc key => record key acc) rows
       (ops.validate result).map fun _ => result) := by
  induction exec with
  | done => rfl
  | step first commit _ ih =>
    simpa [List.foldl_cons, run, first, commit, Except.bind] using ih

theorem public_counts_of_trace {ops : Ops G A E} {gates : List (Command G)}
    {rng final : Cursor} {keys : List Key}
    (exec : Complete ops gates [] rng keys final)
    (valid : ops.validate (aggregate keys) = .ok ())
    (width : Nat) (shape : ∀ k ∈ keys, k.length = width ∧ ∀ limb ∈ k, limb < 2^64) :
    (run ops gates keys.length [] rng).map (List.map ActualHistogram.encodeRow) =
      .ok (aggregate (keys.map (sourceKey 0 0))) := by
  rw [run_of_complete exec]
  change ((ops.validate (aggregate keys)).map (fun _ => aggregate keys)).map
    (List.map ActualHistogram.encodeRow) = _
  rw [valid]
  change Except.ok ((aggregate keys).map ActualHistogram.encodeRow) = _
  rw [ActualHistogram.encoded_counts width keys shape]

-- At a strictly positive remaining length, an error from the next shot
-- (including selection/collapse/writer) or its sparse allocation wins over
-- any later operation. Already accumulated rows never escape with the error.
theorem first_failure_after_prefix {ops : Ops G A E} {gates : List (Command G)}
    {rows : Rows} {rng final : Cursor} {keys : List Key}
    (exec : Complete ops gates rows rng keys final) (remaining : Nat) (err : E)
    (fail : ∃ tailCursor key,
      next ops gates final = .error err ∨
      next ops gates final = .ok (key, tailCursor) ∧
        ops.commit (keys.foldl (fun acc k => record k acc) rows) key = .error err) :
    run ops gates (keys.length + (remaining+1)) rows rng = .error err := by
  induction exec with
  | done =>
    obtain ⟨cursor, key, failed⟩ := fail
    rcases failed with failed | ⟨ok, failed⟩
    · simp [run, failed, Except.bind]
    · simp [List.foldl] at failed
      simp [run, ok, failed, Except.bind]
  | step first commit _ ih =>
    simpa [List.foldl_cons, List.length, Nat.succ_add, run, first, commit, Except.bind]
      using ih fail

theorem measurement_handoff (ops : Ops G A E) (a : A) (key : Key) (cursor nextRng : Cursor)
    (targets cbits : List Nat) (picked : Nat) (collapsed : A) (updated : Key)
    (selects : ops.select a targets cursor = .ok (picked, nextRng))
    (projects : ops.collapse a targets picked = .ok collapsed)
    (writes : ops.write key cbits picked = .ok updated)
    (rest : List (Command G)) :
    commands ops a key cursor (.measure targets cbits :: rest) =
      commands ops collapsed updated nextRng rest := by
  simp [commands, selects, projects, writes, Except.bind]


def execute (ops : Ops G A E) (gates : List (Command G))
    (preflight : Except E Unit) (seed : Except E Cursor) : Nat → Except E Rows
  | 0 => .ok []
  | n+1 => preflight.bind fun _ => seed.bind fun rng => run ops gates (n+1) [] rng

theorem zero_skips_execution (ops : Ops G A E) (gates : List (Command G))
    (preflight : Except E Unit) (seed : Except E Cursor) :
    execute ops gates preflight seed 0 = .ok [] := rfl

def measurementCount : List (Command G) → Nat
  | [] => 0
  | .gate _ :: rest => measurementCount rest
  | .measure _ _ :: rest => measurementCount rest + 1

def afterDraws (advance : Cursor → Cursor) : Nat → Cursor → Cursor
  | 0, seed => seed
  | n+1, seed => afterDraws advance n (advance seed)

theorem cursor_of_success (ops : Ops G A E) (advance : Cursor → Cursor)
    (draw : ∀ a targets cursor picked nextRng,
      ops.select a targets cursor = .ok (picked, nextRng) → nextRng = advance cursor)
    (gates : List (Command G)) (a : A) (key result : Key) (seed final : Cursor)
    (ran : commands ops a key seed gates = .ok (result, final)) :
    final = afterDraws advance (measurementCount gates) seed := by
  induction gates generalizing a key seed with
  | nil =>
    rw [commands] at ran
    exact (congrArg Prod.snd (Except.ok.inj ran)).symm
  | cons command rest ih =>
    cases command with
    | gate g =>
      cases step : ops.gate a g with
      | error err => simp [commands, step, Except.bind] at ran
      | ok updated =>
        exact ih updated key seed (by simpa [commands, step, Except.bind] using ran)
    | measure targets cbits =>
      rcases h : ops.select a targets seed with err | ⟨picked, cursor⟩
      · simp [commands, h, Except.bind] at ran
      have advanced := draw a targets seed picked cursor h
      cases projection : ops.collapse a targets picked with
      | error err => simp [commands, h, projection, Except.bind] at ran
      | ok projected =>
        cases writing : ops.write key cbits picked with
        | error err => simp [commands, h, projection, writing, Except.bind] at ran
        | ok out =>
          have next := ih projected out cursor (by simpa [commands, h, projection, writing, Except.bind] using ran)
          rw [advanced] at next
          simpa only [measurementCount, afterDraws] using next


private theorem next_cursor (ops : Ops G A E) (gates : List (Command G))
    (seed final : Cursor) (key : Key)
    (draw : ∀ a targets cursor picked nextRng,
      ops.select a targets cursor = .ok (picked, nextRng) → nextRng = sourceAdvance cursor)
    (ran : next ops gates seed = .ok (key, final)) :
    final = afterDraws sourceAdvance (measurementCount gates) seed := by
  unfold next at ran
  cases words : ops.newWords with
  | error err => simp [words, Except.bind] at ran
  | ok startingKey =>
    cases initial : ops.newState with
    | error err => simp [words, initial, Except.bind] at ran
    | ok state =>
      apply cursor_of_success ops sourceAdvance draw gates state startingKey key seed final
      simpa [words, initial, Except.bind] using ran

private theorem afterDraws_append (advance : Cursor → Cursor) (a b : Nat) (initial : Cursor) :
    afterDraws advance b (afterDraws advance a initial) = afterDraws advance (a+b) initial := by
  induction a generalizing initial with
  | zero => simp only [afterDraws, Nat.zero_add]
  | succ a ih => simpa only [afterDraws, Nat.succ_add] using ih (advance initial)

theorem trace_carries_seed {ops : Ops G A E} {gates : List (Command G)}
    {rows : Rows} {initial final : Cursor} {keys : List Key}
    (trace : Complete ops gates rows initial keys final)
    (draw : ∀ a targets cursor picked nextRng,
      ops.select a targets cursor = .ok (picked, nextRng) → nextRng = sourceAdvance cursor) :
    final = afterDraws sourceAdvance (keys.length * measurementCount gates) initial := by
  induction trace with
  | done => simp only [List.length_nil, Nat.zero_mul, afterDraws]
  | step first _ _ ih =>
    rw [ih, next_cursor ops gates _ _ _ draw first, afterDraws_append]
    simp only [List.length_cons, Nat.add_mul, Nat.one_mul, Nat.add_comm]

abbrev Batch := Rows × Cursor

-- The private state carried by compiled try_each_shot is not returned on
-- error. In particular, the cursor need not be rolled back on failure.
def observe : core.result.Result Unit E × Batch → Except E Batch
  | (.Ok (), state) => .ok state
  | (.Err err, _) => .error err

def finish (ops : Ops G A E) (result : core.result.Result Unit E × Batch) :
    Except E Rows :=
  (observe result).bind fun state => (ops.validate state.1).map fun _ => state.1

def oneShot (ops : Ops G A E) (gates : List (Command G)) (state : Batch) :
    Except E Batch :=
  (next ops gates state.2).bind fun (key, cursor) =>
    (ops.commit state.1 key).map fun _ => (record key state.1, cursor)

private theorem run_succ (ops : Ops G A E) (gates : List (Command G)) (state : Batch) (n : Nat) :
    run ops gates (n+1) state.1 state.2 =
      (oneShot ops gates state).bind fun out => run ops gates n out.1 out.2 := by
  rw [run, oneShot]
  cases found : next ops gates state.2 with
  | error err => rfl
  | ok keyCursor =>
    obtain ⟨key, cursor⟩ := keyCursor
    cases accepted : ops.commit state.1 key <;> simp only [Except.bind, Except.map, accepted]

theorem finish_replay (ops : Ops G A E) (gates : List (Command G))
    (behavior : Batch → core.result.Result Unit E × Batch)
    (closureMeaning : ∀ s, observe (behavior s) = oneShot ops gates s)
    (n : Nat) (start : Batch) :
    finish ops (ActualRepeat.replay behavior n start) = run ops gates n start.1 start.2 := by
  induction n generalizing start with
  | zero => rfl
  | succ n ih =>
    rw [run_succ, ← closureMeaning]
    rcases result : behavior start with ⟨tag, nextState⟩
    cases tag with
    | Ok done =>
      cases done
      simpa [ActualRepeat.replay, result, observe, Except.bind] using ih nextState
    | Err err =>
      simp [ActualRepeat.replay, result, observe, finish, Except.bind]

theorem repeat_reuses_actual_driver (ops : Ops G A E) (gates : List (Command G))
    (driver : core.ops.function.FnMut Batch Unit (core.result.Result Unit E))
    (behavior : Batch → core.result.Result Unit E × Batch)
    (driverMeaning : ∀ s, driver.call_mut s () = .ok (behavior s))
    (closureMeaning : ∀ s, observe (behavior s) = oneShot ops gates s)
    (shots : Usize) (start : Batch) :
    Qulomb_try_each_shot.simulator.cpu.sampling.try_each_shot driver shots start
      ⦃ out => finish ops out = run ops gates shots.val start.1 start.2 ⦄ := by
  apply WP.spec_mono (ActualRepeat.repeated_source_exact driver behavior driverMeaning shots start)
  intro out eq
  rw [eq]
  exact finish_replay ops gates behavior closureMeaning shots.val start


end CpuShotTrace
