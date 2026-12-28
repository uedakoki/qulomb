import NativeShotRestore
import CpuShotController
import GpuDensityExecution
import QuriTrajectoryBridge

namespace GpuShotRestore
open NativeShotRestore CpuShotContract TrajectoryTerminal
open GpuTrajectorySeeded (Backend Draw sourceDraw specifiedDraw)
open QuriTrajectoryBridge (Application counts invoke)
open GpuDensityExecution (visit place placedSpec)

variable {A B E H : Type} {n : Nat} {b : Backend}
abbrev Vector (n : Nat) (A : Type) := Fin n → A × A

-- Coordinates are the admitted complex64 components, including signed zero.
-- No arithmetic or conversion error is part of the copy.
theorem owned (v : Vector n A) : snapshot v = List.ofFn v :=
  (List.zip_of_prod (xs := List.ofFn v) rfl rfl).symm

theorem live_lane (backend : Backend) (v : Vector n A) (i : Fin n) :
    store backend n i.val (snapshot v) = some (v i) := by
  rw [owned]
  cases backend <;> simp [store, Nat.not_le_of_gt i.isLt, i.isLt]

theorem padded_lane (backend : Backend) (v : Vector n A) (j : Nat) (h : n ≤ j) :
    store backend n j (snapshot v) = none := by simp [store, h]

theorem address_fits (backend : Backend) (fits : n < 2^64) (i : Fin n) :
    n < 2^(width backend n) ∧ i.val < 2^(width backend n) := by
  cases backend <;> simp [width] <;> split <;> omega

-- Reported errors after the respective Rust wrappers. CUDA catches both
-- Err(detail) and unwind; the Metal capability check precedes launch_kernel.
inductive ResetError : Backend → Type where
  | unsupported : ResetError .metal
  | metalLaunch : ResetError .metal
  | cudaLaunch (detail : Option String) : ResetError .cuda

abbrev Error (b : Backend) (E : Type) := E ⊕ ResetError b

structure Frame (n : Nat) (A H : Type) where
  current : H × H
  scratch : H × H
  live : Vector n A
  shot : Nat

-- Each backend supplies its own reached observations. Preparation includes
-- native validation, allocation and ordered descriptor upload. H names the
-- logical owners; a gate may itself replace the active pair.
structure Ports (b : Backend) (n : Nat) (A H B E : Type) where
  beforeUpload : List (A × A) → List (Application A) → Nat → UInt64 → Except E Unit
  uploadReal : List A → Except E Unit
  uploadImag : List A → Except E Unit
  workingAndChannels : List (Application A) → Except E (Frame n A H)
  launch : Nat → H × H → Nat → Except (ResetError b) Unit
  gate : Nat → Frame n A H → Except E ((H × H) × Vector n A)
  preview : Application A → Frame n A H → Except E B
  selectCommit : Application A → Frame n A H → B → Nat → Except E (Vector n A)
  terminal : Frame n A H → Nat → Except E Nat
  overflow : E

abbrev State (n : Nat) (A H : Type) := Frame n A H × Word
abbrev Action (b : Backend) (n : Nat) (A H E : Type) :=
  Stage (State n A H) Unit (Error b E)

variable (p : Ports b n A H B E)

-- The real upload must return before the imaginary one, and both precede
-- workspace allocation, channel preparation and initialize_rng(Some(word)).
-- Errors are observed after resource-stage translation on each backend.
def setup (initial : List (A × A)) (apps : List (Application A)) (shots : Nat) (word : UInt64) :
    Except E (Frame n A H) := do
  p.beforeUpload initial apps shots word
  p.uploadReal (initial.map Prod.fst)
  p.uploadImag (initial.map Prod.snd)
  p.workingAndChannels apps

def copy (backend : Backend) (initial : List (A × A)) (old : Vector n A) : Vector n A :=
  fun i => (store backend n i.val initial).getD (old i)

theorem copy_exact (backend : Backend) (v old : Vector n A) :
    copy backend (snapshot v) old = v := by
  funext i
  simp [copy, live_lane]

def reset (write : Vector n A → Vector n A) : Action b n A H E := fun (f, w) =>
  match p.launch f.shot f.current (width b n) with
  | .error e => (.error (.inr e), f, w)
  | .ok _ => (.ok (), { f with live := write f.live }, w)

def gate (g : Nat) : Action b n A H E := fun (f, w) =>
  match p.gate g f with
  | .error e => (.error (.inl e), f, w)
  | .ok (owner, v) => (.ok (), { f with current := owner, live := v }, w)

def channel (draw : Draw) (app : Application A) : Action b n A H E := fun (f, w) =>
  match p.preview app f with
  | .error e => (.error (.inl e), f, w)
  | .ok weights =>
    let (tick, next) := draw w
    match p.selectCommit app f weights tick with
    | .error e => (.error (.inl e), f, next)
    | .ok v => (.ok (), { f with current := f.scratch, scratch := f.current, live := v }, next)

def terminal (draw : Draw) : Stage (State n A H) Nat (Error b E) := fun (f, w) =>
  let (tick, next) := draw w
  (Except.mapError Sum.inl (p.terminal f tick), { f with shot := f.shot + 1 }, next)

def start : Action b n A H E := fun s => (.ok (), s)

def addGate (g : Nat) (acc : Action b n A H E) := chain acc fun _ => gate p g
def addChannel (draw : Draw) (acc : Action b n A H E) (app : Application A) :=
  chain acc fun _ => channel p draw app

def steps (write : Vector n A → Vector n A) (schedule : Action b n A H E) (draw : Draw) :
    RequestSteps (Frame n A H) (Error b E) where
  reset := reset p write
  schedule := schedule
  terminal := terminal p draw
  insert rows key :=
    if rows.any (fun r => r.1 == key && decide (2^64 ≤ r.2 + 1)) then .error (.inl p.overflow)
    else .ok (addRow key rows)

abbrev Groups (A : Type) := List (List (Application A))

-- Only the length of scan is used by visit (one slot per gate plus tail).
def nativeSteps (initial : List (A × A)) (scan : Groups A) (apps : List (Application A)) :=
  steps p (copy b initial)
    (visit (addGate p) (addChannel p sourceDraw) scan 0
      (apps.map fun a => (a.boundary, a)) start) sourceDraw

-- Specify the callback passed to run independently of the shared steps builder.
-- The error frame models controller state, not rollback of device writes.
theorem native_reset (v : Vector n A) (groups : Groups A) (apps : List (Application A))
    (f : Frame n A H) (w : Word) :
    (nativeSteps p (snapshot v) groups apps).reset (f, w) =
      match p.launch f.shot f.current (width b n) with
      | .ok _ => (.ok (), ⟨f.current, f.scratch, v, f.shot⟩, w)
      | .error err => (.error (.inr err), f, w) := by
  cases h : p.launch f.shot f.current (width b n) <;>
    simp [nativeSteps, steps, reset, h, copy_exact]

-- The snapshot never enters the mutable frame. No old value, including a
-- committed branch in what used to be scratch, supplies an active lane.
theorem after_swap (v : Vector n A) (groups : Groups A) (apps : List (Application A))
    (app : Application A) (f : Frame n A H) (w : Word) (weights : B) (out : Vector n A)
    (ok : p.preview app f = .ok weights)
    (commit : p.selectCommit app f weights (sourceDraw w).1 = .ok out)
    (key : Nat)
    (read : p.terminal { f with current := f.scratch, scratch := f.current, live := out }
      (sourceDraw (sourceDraw w).2).1 = .ok key)
    (launch : p.launch (f.shot + 1) f.scratch (width b n) = .ok ()) :
    chain (channel p sourceDraw app) (fun _ =>
      chain (terminal p sourceDraw) (fun _ =>
        (nativeSteps p (snapshot v) groups apps).reset)) (f, w) =
      (.ok (), ⟨f.scratch, f.current, v, f.shot + 1⟩, (sourceDraw (sourceDraw w).2).2) := by
  simp [chain, channel, ok, commit, terminal, read, Except.mapError, native_reset, launch]

def reference (v : Vector n A) (groups : Groups A) :=
  steps p (fun _ => v)
    (placedSpec (addGate p) (addChannel p specifiedDraw) groups 0 start) specifiedDraw

def Placed (groups : Groups A) (apps : List (Application A)) :=
  place 0 groups = apps.map fun a => (a.boundary, a)

theorem admitted (apps : List (Application A)) (gates : Nat)
    (sorted : apps.Pairwise (fun a c => a.boundary ≤ c.boundary))
    (within : ∀ app ∈ apps, app.boundary ≤ gates) :
    ∃ groups, groups.length = gates + 1 ∧ Placed groups apps := by
  apply GpuDensityExecution.place_complete
  · exact List.pairwise_map.mpr sorted
  · intro row mem
    obtain ⟨app, h, rfl⟩ := List.mem_map.mp mem
    exact ⟨Nat.zero_le _, by simpa using Nat.lt_succ_of_le (within app h)⟩

theorem shot_refines (v : Vector n A) (groups : Groups A) (apps : List (Application A))
    (placed : Placed groups apps) :
    nativeSteps p (snapshot v) groups apps = reference p v groups := by
  unfold nativeSteps reference
  rw [← placed, GpuDensityExecution.placement_refines,
    funext (GpuTrajectorySeeded.source_draw_eq), funext (copy_exact b v)]

def dispatch (groups : Groups A) (count : Nat) :
    QuriTrajectoryBridge.Dispatch A (Vector n A) (Error b E) :=
  fun v shots word get =>
    let apps := (List.range count).filterMap get
    let initial := snapshot v
    match setup p initial apps shots word with
    | .error e => .error (.inl e)
    | .ok f => (CpuShotContract.run (nativeSteps p initial groups apps)
        ({ f with shot := 0 }, GpuTrajectorySeeded.initial b word.toBitVec) [] (List.range shots)).1

def sample (v : Vector n A) (groups : Groups A) (apps : List (Application A))
    (shots cursor : Nat) (stream : Nat → UInt64) :=
  invoke shots cursor stream (.ok (v, apps)) (dispatch p groups apps.length)

variable (v : Vector n A) (groups : Groups A) (apps : List (Application A))
    (shots cursor : Nat) (stream : Nat → UInt64)

theorem public_result (positive : shots ≠ 0) (placed : Placed groups apps) :
    sample p v groups apps shots cursor stream =
      (cursor + 1, match setup p (List.ofFn v) apps shots (stream cursor) with
        | .error e => .error (.inl e)
        | .ok f => (CpuShotContract.run (reference p v groups)
            ({ f with shot := 0 }, (stream cursor).toBitVec) [] (List.range shots)).1.map counts) := by
  unfold sample
  rw [QuriTrajectoryBridge.released_to_native _ _ positive]
  simp only [dispatch, List.filterMap_range_getElem?, shot_refines p v groups apps placed,
    GpuTrajectorySeeded.initial_eq]
  rw [owned]
  cases setup p (List.ofFn v) apps shots (stream cursor) <;> rfl

theorem setup_stops (positive : shots ≠ 0) (e : E)
    (failed : setup p (List.ofFn v) apps shots (stream cursor) = .error e) :
    sample p v groups apps shots cursor stream = (cursor + 1, .error (.inl e)) := by
  unfold sample
  rw [QuriTrajectoryBridge.released_to_native _ _ positive]
  simp only [dispatch, List.filterMap_range_getElem?, owned, failed, Except.map]

theorem real_upload_stops (positive : shots ≠ 0) (e : E)
    (ready : p.beforeUpload (List.ofFn v) apps shots (stream cursor) = .ok ())
    (failed : p.uploadReal ((List.ofFn v).map Prod.fst) = .error e) :
    sample p v groups apps shots cursor stream = (cursor + 1, .error (.inl e)) := by
  apply setup_stops p v groups apps shots cursor stream positive
  simp only [setup, ready, failed, bind, Except.bind]

abbrev beginShot (f : Frame n A H) (word : UInt64) : State n A H :=
  ({ f with shot := 0 }, word.toBitVec)

-- No suffix can change a reached failure. The internal frame is retained by
-- the abstract controller, but neither it nor a prefix histogram is returned.
theorem first_error (positive : shots ≠ 0) (placed : Placed groups apps)
    (f : Frame n A H) (ready : setup p (List.ofFn v) apps shots (stream cursor) = .ok f)
    (front keys pending : List Nat) (idx : Nat) (batch : List.range shots = front ++ idx :: pending)
    (before reached : State n A H) (rows : Rows) (err : Error b E)
    (len : keys.length = front.length)
    (prior : successful (reference p v groups) (beginShot f (stream cursor)) [] keys before rows)
    (failed : shot (reference p v groups) before = (.error err, reached) ∨
      ∃ key, shot (reference p v groups) before = (.ok key, reached) ∧
        (reference p v groups).insert rows key = .error err) :
    sample p v groups apps shots cursor stream = (cursor + 1, .error err) := by
  have stop := first_failure_after_prefix _ _ _ _ _ _ front keys pending idx err len prior failed
  rw [public_result p v groups apps shots cursor stream positive placed, ready, batch]
  unfold beginShot at stop
  simp only [stop, Except.map]

theorem restore_stops (positive : shots ≠ 0) (placed : Placed groups apps)
    (f : Frame n A H) (ready : setup p (List.ofFn v) apps shots (stream cursor) = .ok f)
    (front keys pending : List Nat) (idx : Nat) (batch : List.range shots = front ++ idx :: pending)
    (before : State n A H) (rows : Rows) (err : ResetError b)
    (len : keys.length = front.length)
    (prior : successful (reference p v groups) (beginShot f (stream cursor)) [] keys before rows)
    (failed : p.launch before.1.shot before.1.current (width b n) = .error err) :
    shot (reference p v groups) before = (.error (.inr err), before) ∧
    sample p v groups apps shots cursor stream = (cursor + 1, .error (.inr err)) := by
  have stopped : shot (reference p v groups) before = (.error (.inr err), before) := by
    rw [← shot_refines p v groups apps placed]
    obtain ⟨state, w⟩ := before
    simp [shot, chain, native_reset, failed]
  exact ⟨stopped, first_error p v groups apps shots cursor stream positive placed f ready
    front keys pending idx batch before before rows _ len prior (.inl stopped)⟩

private def Advances (k : Nat) (act : Action b n A H E) : Prop :=
  ∀ s t, act s = (.ok (), t) → t.2 = MeasurementSeed.advance^[k] s.2

private theorem then_advance {i j : Nat} {a c : Action b n A H E}
    (ha : Advances i a) (hc : Advances j c) :
    Advances (i+j) (chain a fun _ => c) := by
  intro s t done
  rcases h : a s with ⟨r, mid⟩
  cases r with
  | error e => simp [chain, h] at done
  | ok u =>
    cases u
    rw [hc mid t (by simpa [chain, h] using done), ha _ _ h, Nat.add_comm,
      Function.iterate_add_apply]

private theorem group_advance (xs : List (Application A)) (k : Nat) (a : Action b n A H E)
    (ha : Advances k a) :
    Advances (k + xs.length) (xs.foldl (addChannel p specifiedDraw) a) := by
  induction xs generalizing k a with
  | nil => exact ha
  | cons x xs ih =>
    have one : Advances 1 (channel p specifiedDraw x) := by
      rintro ⟨f, w⟩ t done
      simp only [channel, specifiedDraw] at done
      split at done <;> try solve | cases done
      split at done <;> try solve | cases done
      exact (congrArg Prod.snd (Prod.mk.inj done).2).symm
    rw [List.foldl_cons, List.length_cons, show k + (xs.length + 1) = k + 1 + xs.length by omega]
    exact ih _ _ (then_advance ha one)

private theorem schedule_advance (gs : Groups A) (g k : Nat) (a : Action b n A H E)
    (ha : Advances k a) :
    Advances (k + (place g gs).length)
      (placedSpec (addGate p) (addChannel p specifiedDraw) gs g a) := by
  induction gs generalizing g k a with
  | nil => exact ha
  | cons xs tail ih =>
    have progress := group_advance p xs k a ha
    cases tail with
    | nil => simpa [place, placedSpec] using progress
    | cons ys rest =>
      have zero : Advances 0 (gate p g) := by
        rintro ⟨f, w⟩ t done
        simp only [gate] at done
        split at done <;> try solve | cases done
        exact (congrArg Prod.snd (Prod.mk.inj done).2).symm
      have more := ih (g+1) _ _ (then_advance progress zero)
      simpa [place, placedSpec, addGate, Nat.add_assoc] using more

theorem success (positive : shots ≠ 0) (placed : Placed groups apps)
    (f : Frame n A H) (ready : setup p (List.ofFn v) apps shots (stream cursor) = .ok f)
    (lookup : QuriTrajectoryBridge.Counts)
    (published : (sample p v groups apps shots cursor stream).2 = .ok lookup) :
    ∃ rows finish, lookup = counts rows ∧
    rows.Pairwise (fun x y => x.1 < y.1) ∧ (∀ r ∈ rows, 0 < r.2) ∧ totalRows rows = shots ∧
    finish.2 = MeasurementSeed.advance^[shots * (apps.length + 1)] (stream cursor).toBitVec ∧
    ∃ keys, keys.length = shots ∧
      successful (reference p v groups) (beginShot f (stream cursor)) [] keys finish rows ∧
      (∀ key, countAt key rows = keys.count key) ∧
      (∀ key count, (key, count) ∈ rows → lookup key = some count) := by
  rw [public_result p v groups apps shots cursor stream positive placed, ready] at published
  change (CpuShotContract.run (reference p v groups) (beginShot f (stream cursor)) []
    (List.range shots)).1.map counts = .ok lookup at published
  rcases done : CpuShotContract.run (reference p v groups) (beginShot f (stream cursor)) []
    (List.range shots) with ⟨result, finish⟩
  rw [done] at published
  cases result with
  | error e => cases published
  | ok rows =>
    have same : counts rows = lookup := Except.ok.inj published
    subst lookup
    refine ⟨rows, finish, rfl, ?_⟩
    have insert : ∀ rs key updated, (reference p v groups).insert rs key = .ok updated →
        updated = addRow key rs := by
      intro rs key updated
      simp only [reference, steps]
      split <;> simp
      exact Eq.symm
    obtain ⟨keys, len, record, sorted, pos, total, freq⟩ :=
      success_public_view_when_native_steps_match _ insert _ _ _ _ done
    rw [List.length_range] at len total
    refine ⟨sorted, pos, total, ?_, keys, len, record, freq, ?_⟩
    · have advance := schedule_advance p groups 0 0 start (by
        intro s t h
        obtain rfl := (Prod.mk.inj h).2
        rfl)
      rw [placed, List.length_map, Nat.zero_add] at advance
      rw [← len]
      refine cursor_after_completed_shots (reference p v groups) (channels := apps.length)
        ?_ advance ?_ record
      · rintro ⟨state, w⟩ t doneReset
        rw [← shot_refines p v groups apps placed, native_reset] at doneReset
        split at doneReset <;> try solve | cases doneReset
        exact (congrArg Prod.snd (Prod.mk.inj doneReset).2).symm
      · rintro ⟨state, w⟩ key t doneTerminal
        exact (congrArg Prod.snd (Prod.mk.inj doneTerminal).2).symm
    · have unique : (rows.map Prod.fst).Nodup :=
        List.pairwise_map.mpr (sorted.imp fun h => Nat.ne_of_lt h)
      exact fun _ _ => QuriTrajectoryBridge.native_count_at rows unique

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``owned, ``live_lane, ``padded_lane, ``address_fits, ``copy_exact, ``native_reset,
      ``after_swap, ``admitted, ``shot_refines, ``public_result, ``setup_stops, ``real_upload_stops,
      ``first_error, ``restore_stops, ``success] do
    let extra := (← Lean.collectAxioms name).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do Lean.throwError m!"unexpected shot restore axiom: {name} {extra}"
  Lean.logInfo "QSV shot restore: live lanes, ordered results, first error and counts checked"

end GpuShotRestore
