import MeasurementSeed
import TrajectoryTerminal

/-!
An interface obligation, not a translation of the native callback/allocator.
The same internal frame is threaded through reset, schedule and terminal;
failure retains the actually reached frame without publishing prior counts.
-/
namespace CpuShotContract
open TrajectoryTerminal

abbrev Word := BitVec 64
abbrev Stage S A E := S → Except E A × S

structure RequestSteps (S E : Type) where
  reset : Stage (S × Word) Unit E
  schedule : Stage (S × Word) Unit E
  terminal : Stage (S × Word) Nat E
  insert : Rows → Nat → Except E Rows

def chain {S E A B : Type} (a : Stage S A E) (b : A → Stage S B E) : Stage S B E :=
  fun s => match a s with
    | (.error e, reached) => (.error e, reached)
    | (.ok value, reached) => b value reached

def shot {S E} (steps : RequestSteps S E) : Stage (S × Word) Nat E :=
  chain steps.reset fun _ => chain steps.schedule fun _ => steps.terminal

def run {S E} (steps : RequestSteps S E) :
    (S × Word) → Rows → List Nat → Except E Rows × (S × Word)
  | state, rows, [] => (.ok rows,state)
  | state, rows, _ :: tail =>
    match shot steps state with
    | (.error e, reached) => (.error e,reached)
    | (.ok key, reached) =>
      match steps.insert rows key with
      | .error e => (.error e,reached)
      | .ok updated => run steps reached updated tail

def window {S E} (steps : RequestSteps S E) (traceState : S × Word)
    (rows : Rows) (key : Nat) (after : S × Word) (updated : Rows) : Prop :=
  shot steps traceState = (.ok key,after) ∧ steps.insert rows key = .ok updated

def successful {S E} (steps : RequestSteps S E) (initial : S × Word) (rows : Rows)
    (keys : List Nat) (finish : S × Word) (finalRows : Rows) : Prop :=
  match keys with
  | [] => initial = finish ∧ rows = finalRows
  | key :: tail => ∃ after updated, window steps initial rows key after updated ∧
      successful steps after updated tail finish finalRows

theorem success_records_exact_keys {S E} (steps : RequestSteps S E)
    (initial finish : S × Word) (rows finalRows : Rows) (shots : List Nat)
    (complete : run steps initial rows shots = (.ok finalRows,finish)) :
    ∃ keys, keys.length = shots.length ∧ successful steps initial rows keys finish finalRows := by
  induction shots generalizing initial rows with
  | nil =>
    exact ⟨[],rfl, (Prod.mk.inj complete).2,
      Except.ok.inj (Prod.mk.inj complete).1⟩
  | cons id tail ih =>
    cases hs : shot steps initial with
    | mk result after =>
      cases result with
      | error e => simp [run,hs] at complete
      | ok key =>
        cases hi : steps.insert rows key with
        | error e => simp [run,hs,hi] at complete
        | ok updated =>
          obtain ⟨keys,len,done⟩ := ih after updated (by simpa [run,hs,hi] using complete)
          exact ⟨key::keys,by simp [len],after,updated,⟨hs,hi⟩,done⟩

-- No suffix is visited, and even a completed front is not returned.
theorem first_failure_after_prefix {S E} (steps : RequestSteps S E)
    (initial before reached : S × Word) (rows collected : Rows)
    (front keys pending : List Nat) (failedId : Nat) (err : E)
    (len : keys.length = front.length)
    (prior : successful steps initial rows keys before collected)
    (failure : shot steps before = (.error err,reached) ∨
      ∃ key, shot steps before = (.ok key,reached) ∧ steps.insert collected key = .error err) :
    run steps initial rows (front ++ failedId :: pending) = (.error err,reached) := by
  induction front generalizing initial rows keys with
  | nil =>
    have empty : keys = [] := List.length_eq_zero_iff.mp (by simpa using len)
    subst keys
    obtain ⟨a,b⟩ := prior
    subst initial
    subst rows
    rcases failure with h | ⟨key,h,i⟩
    · simp [run,h]
    · simp [run,h,i]
  | cons head tail ih =>
    cases keys with
    | nil => simp at len
    | cons key rest =>
      obtain ⟨next,updated,⟨hs,hi⟩,proof⟩ := prior
      simpa [run,hs,hi] using ih next updated rest (by simpa using len) proof

theorem successful_count_and_order {S E} (steps : RequestSteps S E)
    (bridge : ∀ rows key updated, steps.insert rows key = .ok updated → updated = addRow key rows)
    (initial finish : S × Word) (rows result : Rows) (keys : List Nat)
    (record : successful steps initial rows keys finish result)
    (ordered : rows.Pairwise (fun x y => x.1 < y.1)) :
    result.Pairwise (fun x y => x.1 < y.1) ∧ totalRows result = totalRows rows + keys.length := by
  induction keys generalizing initial rows with
  | nil =>
    have h := record.2
    subst result
    exact ⟨ordered,by simp⟩
  | cons key rest ih =>
    obtain ⟨next,updated,⟨_,added⟩,tail⟩ := record
    have eq := bridge rows key updated added
    subst updated
    obtain ⟨sorted,count⟩ := ih next (addRow key rows) tail (add_preserves_sorted key rows ordered)
    refine ⟨sorted,?_⟩
    simp only [add_total,List.length_cons] at count ⊢
    omega

def countAt (k : Nat) : Rows → Nat
  | [] => 0
  | (j,n) :: tail => (if j = k then n else 0) + countAt k tail

theorem count_add (seen key : Nat) (rows : Rows) :
    countAt seen (addRow key rows) = countAt seen rows + if key = seen then 1 else 0 := by
  induction rows with
  | nil => simp [addRow,countAt]
  | cons pair tail ih =>
    rcases pair with ⟨j,n⟩
    by_cases lt : key < j
    · simp only [addRow]
      rw [ite_eq_left lt]
      simp only [countAt]
      omega
    · by_cases eq : key = j
      · subst j
        simp only [addRow]
        rw [ite_eq_right (Nat.lt_irrefl _), ite_true]
        simp only [countAt]
        split <;> omega
      · simp only [addRow]
        rw [ite_eq_right lt, ite_eq_right eq]
        simp only [countAt, ih, Nat.add_assoc]

theorem successful_key_frequency {S E} (steps : RequestSteps S E)
    (bridge : ∀ rows key updated, steps.insert rows key = .ok updated → updated = addRow key rows)
    (initial finish : S × Word) (rows result : Rows) (keys : List Nat)
    (record : successful steps initial rows keys finish result) (seen : Nat) :
    countAt seen result = countAt seen rows + keys.count seen := by
  induction keys generalizing initial rows with
  | nil =>
    have h := record.2
    subst result
    simp
  | cons key rest ih =>
    obtain ⟨next,updated,⟨_,added⟩,tail⟩ := record
    rw [ih next updated tail, bridge _ _ _ added, count_add]
    by_cases one : key = seen
    · simp [one]
      omega
    · simp [one]

private theorem add_keeps_positive (key : Nat) (rows : Rows)
    (pos : ∀ r ∈ rows, 0 < r.2) : ∀ r ∈ addRow key rows, 0 < r.2 := by
  induction rows with
  | nil =>
    intro row member
    have eq : row = (key,1) := by simpa [addRow] using member
    subst row
    exact Nat.zero_lt_succ 0
  | cons pair tail ih =>
    rcases pair with ⟨j,n⟩
    by_cases lt : key < j
    · intro r member
      rw [addRow, ite_eq_left lt] at member
      rcases List.mem_cons.mp member with rfl | before
      · exact Nat.zero_lt_succ 0
      · exact pos _ before
    · by_cases eq : key = j
      · intro r member
        rw [addRow, ite_eq_right lt, ite_eq_left eq] at member
        rcases List.mem_cons.mp member with rfl | before
        · omega
        · exact pos _ (List.mem_cons_of_mem _ before)
      · intro r member
        rw [addRow, ite_eq_right lt, ite_eq_right eq] at member
        rcases List.mem_cons.mp member with rfl | more
        · exact pos _ (by simp)
        · exact ih (fun row hr => pos row (List.mem_cons_of_mem _ hr)) _ more

private theorem successful_positive {S E} (steps : RequestSteps S E)
    (bridge : ∀ rows key updated, steps.insert rows key = .ok updated → updated = addRow key rows)
    (initial finish : S × Word) (rows result : Rows) (keys : List Nat)
    (record : successful steps initial rows keys finish result)
    (pos : ∀ r ∈ rows, 0 < r.2) : ∀ r ∈ result, 0 < r.2 := by
  induction keys generalizing initial rows with
  | nil =>
    have h := record.2
    subst result
    exact pos
  | cons key rest ih =>
    obtain ⟨next,updated,⟨_,added⟩,tail⟩ := record
    have eq := bridge rows key updated added
    subst updated
    exact ih next (addRow key rows) tail (add_keeps_positive key rows pos)

theorem success_public_view_when_native_steps_match {S E} (steps : RequestSteps S E)
    (bridge : ∀ rows key updated, steps.insert rows key = .ok updated → updated = addRow key rows)
    (initial finish : S × Word) (result : Rows) (shots : List Nat)
    (nativeSuccess : run steps initial [] shots = (.ok result,finish)) :
    ∃ keys, keys.length = shots.length ∧ successful steps initial [] keys finish result ∧
      result.Pairwise (fun x y => x.1 < y.1) ∧ (∀ r ∈ result, 0 < r.2) ∧
      totalRows result = shots.length ∧ (∀ seen, countAt seen result = keys.count seen) := by
  obtain ⟨keys, len, record⟩ := success_records_exact_keys steps initial finish [] result shots nativeSuccess
  obtain ⟨ord, count⟩ := successful_count_and_order steps bridge initial finish [] result keys record (by simp)
  refine ⟨keys,len,record,ord,successful_positive steps bridge initial finish [] result keys record (by simp),?_,?_⟩
  · simpa [totalRows,len] using count
  · intro seen
    simpa [countAt] using successful_key_frequency steps bridge initial finish [] result keys record seen

theorem terminal_reads_committed_frame {S E} (steps : RequestSteps S E)
    (initial ready committed : S × Word)
    (reset : steps.reset initial = (.ok (),ready))
    (schedule : steps.schedule ready = (.ok (),committed)) :
    shot steps initial = steps.terminal committed := by
  simp [shot,chain,reset,schedule]

/-- The public terminal key is exactly the selected basis index when it
fits u64. A sampler error is unchanged; an unrepresentable index is not
replaced by a different successful key. -/
def terminalKey {E : Type} (overflow : E) : Except E Nat → Except E Nat
  | .error e => .error e
  | .ok key => if key < 2^64 then .ok key else .error overflow

/-- Exact cursor semantics for a reached guarded draw. Input verification may
fail without a draw; already consumed draws are not rewound on a later error.
The numerical use of the integer grid is supplied by the admitted continuation. -/
def guardedDraw {S B A E : Type}
    (check : S → Except E B × S) (sample : S → B → Nat → Except E A × S)
    (frame : S × Word) : Except E A × (S × Word) :=
  match check frame.1 with
  | (.error e, state) => (.error e,(state,frame.2))
  | (.ok input, state) =>
    let next := MeasurementSeed.advance frame.2
    let (r, after) := sample state input (next.toNat / 2048)
    (r,(after,next))

theorem cursor_after_completed_shots {S E : Type} (steps : RequestSteps S E)
    {channels : Nat}
    (reset : ∀ start ready, steps.reset start = (.ok (),ready) → ready.2 = start.2)
    (schedule : ∀ before after, steps.schedule before = (.ok (),after) →
      after.2 = MeasurementSeed.advance^[channels] before.2)
    (terminal : ∀ before key after, steps.terminal before = (.ok key,after) →
      after.2 = MeasurementSeed.advance before.2)
    {initial finish : S × Word} {rows result : Rows} {keys : List Nat}
    (done : successful steps initial rows keys finish result) :
    finish.2 = MeasurementSeed.advance^[keys.length * (channels + 1)] initial.2 := by
  induction keys generalizing initial rows with
  | nil =>
    simp [← done.1]
  | cons key rest ih =>
    obtain ⟨after,updated,⟨shotOk,_⟩,tail⟩ := done
    rcases resetEq : steps.reset initial with ⟨r,ready⟩
    cases r with
    | error e => simp [shot,chain,resetEq] at shotOk
    | ok u =>
      cases u
      rcases scheduleEq : steps.schedule ready with ⟨r,committed⟩
      cases r with
      | error e => simp [shot,chain,resetEq,scheduleEq] at shotOk
      | ok u =>
        cases u
        have termOk : steps.terminal committed = (.ok key,after) :=
          (terminal_reads_committed_frame steps initial ready committed resetEq scheduleEq).symm.trans shotOk
        rw [ih tail, terminal committed key after termOk,
          schedule ready committed scheduleEq, reset initial ready resetEq]
        rw [← Function.iterate_succ_apply' MeasurementSeed.advance channels initial.2,
          ← Function.iterate_add_apply MeasurementSeed.advance, List.length_cons, Nat.succ_mul]

end CpuShotContract

/-! Independent interface: these are the obligations to use the per-shot law
of CpuShotContract. Matching compiler roles licenses an abstract
interpretation, not a theorem interpreting arbitrary Rust or its leaf calls. -/
namespace CpuShotController

structure Route where
  sameCursor : Bool
  cursorWriteback : Bool
  terminalReadsCommit : Bool
  terminalKeyToPublishedOwner : Bool
  resetToScheduleOnlyOnSuccess : Bool
  scheduleToTerminalOnlyOnSuccess : Bool
  terminalToInsertOnlyOnSuccess : Bool
  insertionErrorStops : Bool
  gateUsesLivePlanes : Bool
  shotRangeFromRequest : Bool
  deriving DecidableEq

def required : Route where
  sameCursor := true
  cursorWriteback := true
  terminalReadsCommit := true
  terminalKeyToPublishedOwner := true
  resetToScheduleOnlyOnSuccess := true
  scheduleToTerminalOnlyOnSuccess := true
  terminalToInsertOnlyOnSuccess := true
  insertionErrorStops := true
  gateUsesLivePlanes := true
  shotRangeFromRequest := true

open CpuShotContract in
def abstractShot {S E} (route : Route) (steps : RequestSteps S E) (frame : S × Word) :
    Option (Except E Nat × (S × Word)) :=
  if route = required then some (shot steps frame) else none

open CpuShotContract TrajectoryTerminal in
def abstractRun {S E} (route : Route) (steps : RequestSteps S E)
    (frame : S × Word) (rows : Rows) (shots : List Nat) :
    Option (Except E Rows × (S × Word)) :=
  if route = required then some (run steps frame rows shots) else none

end CpuShotController
