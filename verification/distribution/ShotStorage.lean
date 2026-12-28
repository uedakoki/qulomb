namespace ShotStorage

-- Packed shot rows share one aligned allocation per plane.
def rounded (alignment bytes : Nat) : Nat :=
  if bytes % alignment = 0 then bytes else bytes + (alignment - bytes % alignment)

theorem padding {alignment : Nat} (a : 0 < alignment) (bytes : Nat) :
    bytes ≤ rounded alignment bytes ∧ rounded alignment bytes ≤ bytes + (alignment - 1) := by
  have := Nat.mod_lt bytes a
  unfold rounded
  split <;> omega

def actual (alignment rows : Nat) (sizes : List Nat) : Nat :=
  (sizes.map fun n => rounded alignment (rows * n)).sum

theorem charge {alignment rows : Nat} (a : 0 < alignment) (sizes : List Nat) :
    actual alignment rows sizes ≤ rows * sizes.sum + sizes.length * (alignment - 1) := by
  induction sizes with
  | nil => simp [actual]
  | cons n ns ih =>
    have head := (padding a (rows * n)).2
    change rounded alignment (rows * n) + actual alignment rows ns ≤ _
    rw [List.sum_cons, List.length_cons, Nat.mul_add, Nat.succ_mul]
    omega

-- Size zero means that the corresponding optional buffer is absent.
structure Row where
  state : Nat
  classical : Nat
  probability : Nat
  outcome : Nat
  tree : Nat
  sparse : Nat

def planes (r : Row) (scratch : Bool) : List Nat :=
  let extra := if scratch then r.state else 0
  [r.state, r.state, extra, extra, r.classical, r.probability, r.outcome, 4,
    r.tree, r.sparse].filter (· != 0)

def metadata (r : Row) (alignment : Nat) := if r.sparse = 0 then 0 else 16 + (alignment - 1)

theorem storage_bound {r : Row} {scratch : Bool} {alignment rows peak budget : Nat}
    (a : 0 < alignment)
    (fits : (planes r scratch).length * (alignment - 1) + metadata r alignment + peak +
      rows * (planes r scratch).sum ≤ budget) :
    actual alignment rows (planes r scratch) +
      (if r.sparse = 0 then 0 else rounded alignment 16) + peak ≤ budget := by
  have := charge (rows := rows) a (planes r scratch)
  have := (padding a 16).2
  unfold metadata at fits
  split <;> split at fits <;> omega

theorem live_row {count capacity row basis n : Nat}
    (active : row < count) (fits : count ≤ capacity) (valid : basis < 2^n) :
    row * 2^n + basis < (row+1) * 2^n ∧
    (row+1) * 2^n ≤ count * 2^n ∧ count * 2^n ≤ capacity * 2^n := by
  exact ⟨by rw [Nat.succ_mul]; omega, Nat.mul_le_mul_right _ active, Nat.mul_le_mul_right _ fits⟩

-- CUDA trims bytes to the active rows before decoding either status or classical words.
def prefixBytes (capacity count width : Nat) :=
  let allocated := capacity * width * 4
  let trim := allocated - count * width * 4
  allocated - trim

theorem active_prefix {count capacity : Nat} (active : count ≤ capacity) (width : Nat) :
    prefixBytes capacity count width = count * width * 4 := by
  have := Nat.mul_le_mul_right 4 (Nat.mul_le_mul_right width active)
  exact Nat.sub_sub_self this

def status (codes : List Nat) := codes.find? (· != 0)

theorem first_failure (prior : List Nat) (code : Nat) (tail : List Nat)
    (ok : ∀ x ∈ prior, x = 0) (failed : code ≠ 0) :
    status (prior ++ code :: tail) = some code := by
  induction prior with
  | nil => simp [status, failed]
  | cons x xs ih =>
    have zero := ok x (by simp)
    have rest := ih (fun y mem => ok y (by simp [mem]))
    simpa [status, zero] using rest

theorem inactive_tail (active stale : List Nat) :
    status ((active ++ stale).take active.length) = status active := by
  simp

-- This is the device order in Buffers::allocate. The footprint adds the
-- sparse output row, whose allocation happens only in Metal's finish.
inductive Slot where
  | real | imag | spareReal | spareImag | classical | status | outcome | probability | tree
  | sparse | metadata
  deriving DecidableEq

def allocations (r : Row) (scratch : Bool) (capacity : Nat) : List (Slot × Nat) :=
  [(.real, r.state * capacity), (.imag, r.state * capacity)] ++
  (if scratch then [(.spareReal, r.state * capacity), (.spareImag, r.state * capacity)] else []) ++
  [(.classical, r.classical * capacity), (.status, 4 * capacity), (.outcome, r.outcome * capacity),
    (.probability, r.probability * capacity)] ++
  (if r.tree = 0 then [] else [(.tree, r.tree * capacity)])

def finish (r : Row) (count : Nat) : List (Slot × Nat) :=
  if r.sparse = 0 then [] else [(.sparse, r.sparse * count), (.metadata, 16)]

inductive Stage where
  | preflight (bytes : Nat) | plan | geometry
  | acquire (slot : Slot) (bytes : Nat)
  | initialize | gates | aggregate | sync | readStatus | readClassical | readMeta | readSparse | merge
  deriving DecidableEq

def stage (p : Slot × Nat) := Stage.acquire p.1 p.2

def batch (r : Row) (count : Nat) : List Stage :=
  [.initialize, .gates] ++ (finish r count).map stage ++
  (if r.sparse = 0 then [.sync, .readStatus, .readClassical] else
    [.aggregate, .sync, .readMeta, .readSparse]) ++ [.merge]

def schedule (r : Row) (scratch : Bool) (capacity : Nat) (counts : List Nat) :=
  (allocations r scratch capacity).map stage ++ counts.flatMap (batch r)

def preflight (r : Row) : List Stage :=
  let sizes := [r.state, r.classical, r.probability, r.sparse, 4, r.outcome,
    if r.sparse = 0 then 0 else 16, r.tree]
  (sizes.filter (· != 0)).map Stage.preflight

def run (r : Row) (scratch : Bool) (capacity : Nat) (counts : List Nat) :=
  preflight r ++ [.plan, .geometry] ++ schedule r scratch capacity counts

def visit (check : Stage → Except ε Unit) : List Stage → Except ε Unit
  | [] => .ok ()
  | x :: xs => do check x; visit check xs

theorem stop (check : Stage → Except ε Unit) (before after : List Stage) (bad : Stage)
    (ok : ∀ x ∈ before, check x = .ok ()) (failed : check bad = .error e) :
    visit check (before ++ bad :: after) = .error e := by
  induction before with
  | nil => rw [List.nil_append, visit, failed]; rfl
  | cons x xs ih =>
    rw [List.cons_append, visit, ok x (by simp)]
    exact ih (fun y mem => ok y (by simp [mem]))

theorem cuda_status_precedes_payload (r : Row) (cuda : r.sparse = 0)
    (check : Stage → Except ε Unit) (count : Nat) (later : List Stage)
    (init : check .initialize = .ok ()) (gates : check .gates = .ok ())
    (sync : check .sync = .ok ()) (failed : check .readStatus = .error e) :
    visit check (batch r count ++ later) = .error e := by
  simp only [batch, finish, cuda, ↓reduceIte, List.map_nil, List.append_nil,
    List.cons_append, List.nil_append]
  exact stop check [.initialize, .gates, .sync] (.readClassical :: .merge :: later)
    .readStatus (by simp [init, gates, sync]) failed

theorem first_allocation (r : Row) (scratch : Bool) (capacity : Nat) (counts : List Nat)
    (check : Stage → Except ε Unit) (failed : check (.acquire .real (r.state * capacity)) = .error e) :
    visit check (schedule r scratch capacity counts) = .error e := by
  simp only [schedule, allocations, List.cons_append, List.map_cons, stage, visit,
    failed, bind, Except.bind]

theorem preflight_before_plan (r : Row) (scratch : Bool) (capacity : Nat) (counts : List Nat)
    (check : Stage → Except ε Unit) (before after : List Stage) (bytes : Nat)
    (order : preflight r = before ++ .preflight bytes :: after)
    (ok : ∀ x ∈ before, check x = .ok ()) (failed : check (.preflight bytes) = .error e) :
    visit check (run r scratch capacity counts) = .error e := by
  rw [run, order, List.append_assoc, List.append_assoc, List.cons_append, List.cons_append]
  exact stop check before _ _ ok failed

#print axioms preflight_before_plan
#print axioms stop
#print axioms cuda_status_precedes_payload
#print axioms first_allocation

#print axioms storage_bound
#print axioms live_row
#print axioms active_prefix
#print axioms first_failure
#print axioms inactive_tail

end ShotStorage
