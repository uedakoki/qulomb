import MeasurementSeed
import ActualGpuTrajectorySeed
import TrajectoryTerminal
import Lean.Util.CollectAxioms

namespace GpuTrajectorySeeded
open ActualGpuTrajectorySeed TrajectoryTerminal

abbrev Word := BitVec 64
abbrev Draw := Word → Nat × Word

def specifiedDraw : Draw := fun seed =>
  let next := MeasurementSeed.advance seed
  (next.toNat / 2048, next)

def sourceDraw : Draw := fun seed => (actualGpuTick seed, actualGpuAdvance seed)

theorem source_draw_eq (seed : Word) : sourceDraw seed = specifiedDraw seed := by
  have word : actualGpuAdvance seed = MeasurementSeed.advance seed := by
    change seed * 6364136223846793005#64 + 1 = 6364136223846793005#64 * seed + 1
    rw [BitVec.mul_comm seed]
  unfold sourceDraw specifiedDraw actualGpuTick
  rw [word]

inductive Backend where | metal | cuda

def initial : Backend → Word → Word
  | .metal => metalInitial
  | .cuda => cudaInitial

theorem initial_eq (backend : Backend) (word : Word) : initial backend word = word := by
  cases backend <;> rfl

-- A successful shot with k validated branch observations has those k
-- consecutive pre-cast ticks and the next tick for its terminal observation.
def ticks (draw : Draw) : Nat → Word → List Nat × Word
  | 0, word => ([], word)
  | n+1, word =>
    let (tick, next) := draw word
    let (rest, final) := ticks draw n next
    (tick :: rest, final)

theorem consecutive_ticks (draw : Draw) (p q : Nat) (seed : Word) :
    let first := ticks draw p seed
    let last := ticks draw q first.2
    ticks draw (p + q) seed = (first.1 ++ last.1, last.2) := by
  induction p generalizing seed with
  | zero => simp [ticks]
  | succ p ih =>
    simp only [Nat.succ_add, ticks]
    rcases draw seed with ⟨tick, next⟩
    simp only [ih next, List.cons_append]

def run {E : Type} (draw : Draw) (observe : List Nat → Except E Nat) :
    List Nat → Rows → Word → Except E (Rows × Word)
  | [], rows, word => .ok (rows, word)
  | n :: tail, rows, word =>
    let (values, next) := ticks draw (n+1) word
    match observe values with
    | .error cause => .error cause
    | .ok key => run draw observe tail (addRow key rows) next

theorem native_words {E : Type} (backend : Backend) (seed : Word)
    (observe : List Nat → Except E Nat) (channels : List Nat) :
    run sourceDraw observe channels [] (initial backend seed) =
      run specifiedDraw observe channels [] seed := by
  rw [initial_eq, funext source_draw_eq]

theorem complete_count {E : Type} (draw : Draw) (observe : List Nat → Except E Nat)
    (channels : List Nat) (rows returned : Rows) (seed final : Word)
    (h : run draw observe channels rows seed = .ok (returned, final)) :
    totalRows returned = totalRows rows + channels.length := by
  induction channels generalizing rows seed with
  | nil =>
    have eq := Except.ok.inj h
    simpa using congrArg (fun out => totalRows out.1) eq.symm
  | cons n rest ih =>
    cases seen : observe (ticks draw (n+1) seed).1 with
    | error cause => simp [run, seen] at h
    | ok key =>
      have next := ih _ _ (by simpa [run, seen] using h)
      simp only [add_total] at next
      simp only [List.length_cons]
      omega

theorem run_append {E : Type} (draw : Draw) (observe : List Nat → Except E Nat)
    (before after : List Nat) (rows : Rows) (seed : Word) :
    run draw observe (before ++ after) rows seed =
      (run draw observe before rows seed).bind
        (fun out => run draw observe after out.1 out.2) := by
  induction before generalizing rows seed with
  | nil => rfl
  | cons n rest ih =>
    cases seen : observe (ticks draw (n+1) seed).1 with
    | error cause => simp [run, seen, Except.bind]
    | ok key => simpa [run, seen] using ih (addRow key rows) (ticks draw (n+1) seed).2

-- The inner word is intentionally not public on a typed failure. No
-- prefix histogram or rollback of already reached draws is specified.
theorem first_error {E : Type} (backend : Backend) (observe : List Nat → Except E Nat)
    (before after : List Nat) (n : Nat) (seed reached : Word) (rows : Rows) (e : E)
    (prior : run specifiedDraw observe before [] seed = .ok (rows, reached))
    (failure : observe (ticks specifiedDraw (n+1) reached).1 = .error e) :
    run sourceDraw observe (before ++ n :: after) [] (initial backend seed) = .error e := by
  rw [native_words, run_append, prior]
  simp [run, failure, Except.bind]

-- Index one mathematical tape by its original seed, never by a word
-- returned from a previous shot. The last position of a window is terminal.
def cursorAt (seed : Word) : Nat → Word
  | 0 => seed
  | offset+1 => MeasurementSeed.advance (cursorAt seed offset)

def window (seed : Word) (offset : Nat) : Nat → List Nat
  | 0 => []
  | n+1 =>
    (cursorAt seed (offset+1)).toNat / 2048 :: window seed (offset+1) n

def drawCount : List Nat → Nat
  | [] => 0
  | n :: tail => (n+1) + drawCount tail

def tapeRun {E : Type} (seed : Word) (observe : List Nat → Except E Nat) :
    List Nat → Rows → Nat → Except E (Rows × Word)
  | [], rows, offset => .ok (rows, cursorAt seed offset)
  | n :: tail, rows, offset =>
    match observe (window seed offset (n+1)) with
    | .error e => .error e
    | .ok key => tapeRun seed observe tail (addRow key rows) (offset + (n+1))

theorem ticks_window (seed : Word) (offset n : Nat) :
    ticks specifiedDraw n (cursorAt seed offset) =
      (window seed offset n, cursorAt seed (offset+n)) := by
  induction n generalizing offset with
  | zero => simp [ticks, window]
  | succ n ih =>
    simp only [ticks, specifiedDraw, window]
    rw [show MeasurementSeed.advance (cursorAt seed offset) = cursorAt seed (offset+1) from rfl,
      ih, show offset+1+n = offset+(n+1) by omega]

theorem run_tape_eq {E : Type} (seed : Word) (observe : List Nat → Except E Nat)
    (channels : List Nat) (rows : Rows) (offset : Nat) :
    run specifiedDraw observe channels rows (cursorAt seed offset) =
      tapeRun seed observe channels rows offset := by
  induction channels generalizing rows offset with
  | nil => rfl
  | cons n rest ih =>
    simp only [run, ticks_window, tapeRun]
    cases seen : observe (window seed offset (n+1)) with
    | error cause => rfl
    | ok key => exact ih (addRow key rows) (offset+(n+1))

theorem tape_run_cursor {E : Type} (seed : Word) (observe : List Nat → Except E Nat)
    (channels : List Nat) (rows returned : Rows) (offset : Nat) (final : Word)
    (good : tapeRun seed observe channels rows offset = .ok (returned, final)) :
    final = cursorAt seed (offset + drawCount channels) := by
  induction channels generalizing rows offset with
  | nil =>
    simpa [tapeRun, drawCount] using (congrArg Prod.snd (Except.ok.inj good)).symm
  | cons n rest ih =>
    cases seen : observe (window seed offset (n+1)) with
    | error cause => simp [tapeRun, seen] at good
    | ok key =>
      have next := ih (addRow key rows) (offset+(n+1)) (by simpa [tapeRun, seen] using good)
      simpa [drawCount, Nat.add_assoc] using next

-- Both path results consume the original seed's tape. A failing leaf need
-- not consume its whole window; neither returned rows nor rollback are promised.
theorem public_result {E : Type} (backend : Backend) (observe : List Nat → Except E Nat)
    (seed : Word) (channels before after : List Nat) (n : Nat) :
    run sourceDraw observe channels [] (initial backend seed) =
      tapeRun seed observe channels [] 0 ∧
    (∀ rows final,
      run sourceDraw observe channels [] (initial backend seed) = .ok (rows, final) →
      totalRows rows = channels.length) ∧
    (∀ rows reached e,
      tapeRun seed observe before [] 0 = .ok (rows, reached) →
      observe (window seed (drawCount before) (n+1)) = .error e →
      run sourceDraw observe (before ++ n :: after) [] (initial backend seed) = .error e) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [native_words]
    exact run_tape_eq seed observe channels [] 0
  · intro rows final good
    have same := (native_words backend seed observe channels).symm.trans good
    have size := complete_count specifiedDraw observe channels [] rows seed final same
    simpa [totalRows] using size
  · intro rows reached e prior failure
    have offset : reached = cursorAt seed (drawCount before) := by
      simpa using tape_run_cursor seed observe before [] rows 0 reached prior
    have prefixMatch := run_tape_eq seed observe before [] 0
    apply first_error backend observe before after n seed reached rows e
    · exact prefixMatch.trans prior
    · rw [offset, ticks_window]
      exact failure

example (backend : Backend) (seed : Word) (firstChannels nextChannels : Nat) :
    let first := ticks sourceDraw (firstChannels+1) (initial backend seed)
    let second := ticks sourceDraw (nextChannels+1) first.2
    ticks specifiedDraw ((firstChannels+1)+(nextChannels+1)) seed =
      (first.1 ++ second.1, second.2) := by
  rw [initial_eq, funext source_draw_eq]
  exact consecutive_ticks specifiedDraw (firstChannels+1) (nextChannels+1) seed

example {E : Type} (backend : Backend) (observe : List Nat → Except E Nat)
    (seed : Word) (before after channels : List Nat) (n : Nat)
    (rows : Rows) (reached final : Word) (e : E) :
    run sourceDraw observe channels [] (initial backend seed) =
      tapeRun seed observe channels [] 0 ∧
    (run sourceDraw observe channels [] (initial backend seed) = .ok (rows, final) →
      totalRows rows = channels.length) ∧
    (tapeRun seed observe before [] 0 = .ok (rows, reached) →
      observe (window seed (drawCount before) (n+1)) = .error e →
      run sourceDraw observe (before ++ n :: after) [] (initial backend seed) = .error e) := by
  have checked := public_result backend observe seed channels before after n
  exact ⟨checked.1, checked.2.1 rows final, checked.2.2 rows reached e⟩

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for theoremName in [``public_result, ``consecutive_ticks] do
    let extra := (← Lean.collectAxioms theoremName).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do Lean.throwError m!"unexpected GPU cursor axiom: {extra.toList}"

end GpuTrajectorySeeded
