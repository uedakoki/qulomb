import GpuShotRestore
import NativeController

namespace TrajectoryController
open CpuShotContract NativeCommit NativeController TrajectoryTerminal
variable {A E : Type} {n : Nat}

-- Borrowing is pointwise for both owned variants. A missing component
-- leaves the old lane observable instead of silently assuming a fresh pair.
open NativeShotRestore (borrowInitial InitialPlanes)
def cpuRestore (b : Backend) (x old : A × A) : A × A :=
  let owner : InitialPlanes A A := match b with
    | .cpu64 => .f64 [x.1] [x.2]
    | _ => .f32 [x.1] [x.2]
  match borrowInitial owner with
  | .f32 [r] [i] | .f64 [r] [i] => cpuLane b (r,i)
  | _ => old

-- The active pair is overwritten, even if the previous shot ended in scratch.
def restore (b : Backend) (v old : Fin n → A × A) : Fin n → A × A :=
  match b with
  | .cpu32 | .cpu64 => fun i => cpuRestore b (v i) (old i)
  | .metal => GpuShotRestore.copy .metal (NativeShotRestore.snapshot v) old
  | .cuda => GpuShotRestore.copy .cuda (NativeShotRestore.snapshot v) old

theorem reset_exact (b : Backend) (v old : Fin n → A × A) : restore b v old = v := by
  cases b <;> simp [restore, cpuRestore, borrowInitial, cpuLane, GpuShotRestore.copy_exact]

-- Extensional lower bound of binary_search_by_key on strictly increasing keys.
-- The prefix consists of keys smaller than the requested key.
def splitRows (key : Nat) : Rows → Rows × Rows
  | [] => ([], [])
  | r :: rs =>
    if r.1 < key then
      let (front, tail) := splitRows key rs
      (r :: front, tail)
    else ([], r :: rs)

theorem split_at (key : Nat) (front tail : Rows)
    (lt : ∀ r ∈ front, r.1 < key) (ge : ∀ r ∈ tail, key ≤ r.1) :
    splitRows key (front ++ tail) = (front, tail) := by
  induction front with
  | nil =>
    cases tail with
    | nil => rfl
    | cons r rs => simp [splitRows, Nat.not_lt.mpr (ge r (by simp))]
  | cons r rs ih =>
    simp [splitRows, lt r (by simp), ih (fun x hx => lt x (by simp [hx]))]

-- reserve includes the checked entry/byte calculations and try_reserve_exact.
-- GPU storage is reserved during preparation. Failure carries no rows.
def update (b : Backend) (overflow : E) (reserve : Except E Unit) (key : Nat) (tail : Rows) :
    Except E Rows :=
  let (delta, first, cpu) := writes b
  let missing := (if cpu then reserve else .ok () : Except E Unit).map
    (fun _ => (key,first) :: tail)
  match tail with
  | [] => missing
  | (k,c) :: rest =>
    if k = key then
      if c + delta < 2^64 then .ok ((k,c+delta) :: rest) else .error overflow
    else missing

def insert (b : Backend) (overflow : E) (reserve : Rows → Except E Unit)
    (rows : Rows) (key : Nat) : Except E Rows :=
  let (front, tail) := splitRows key rows
  (update b overflow (reserve rows) key tail).map (front ++ ·)

private theorem updated (b : Backend) (overflow : E) (reserve : Except E Unit)
    (key : Nat) (rows : Rows) :
    ∀ out, (update b overflow reserve key (splitRows key rows).2).map
      ((splitRows key rows).1 ++ ·) = .ok out → out = addRow key rows := by
  induction rows with
  | nil =>
    cases b <;> cases reserve <;> simp [splitRows, update, writes, Except.map, addRow]
  | cons r rs ih =>
    obtain ⟨k,c⟩ := r
    by_cases less : k < key
    · simp only [splitRows, less, ↓reduceIte, addRow, Nat.not_lt.mpr less.le,
        Nat.ne_of_gt less, List.cons_append]
      cases h : update b overflow reserve key (splitRows key rs).2 with
      | error e => simp [Except.map]
      | ok tail =>
        have eq := ih ((splitRows key rs).1 ++ tail) (by rw [h]; rfl)
        simp [Except.map, eq]
    · by_cases eq : k = key
      · subst k
        by_cases fits : c + 1 < 18446744073709551616 <;> cases b <;>
          simp [splitRows, update, writes, Except.map, addRow, fits]
      · have lt : key < k := by omega
        cases b <;> cases reserve <;>
          simp [splitRows, less, update, writes, eq, Except.map, addRow, lt]

theorem insert_exact (b : Backend) (overflow : E) (reserve : Rows → Except E Unit)
    (rows : Rows) (key : Nat) (out : Rows) (ok : insert b overflow reserve rows key = .ok out) :
    out = addRow key rows := updated b overflow (reserve rows) key rows out ok

-- The standard-library lookup contract gives exactly this split on ordered rows.
-- A hit checks u64 overflow and never consults allocation. A miss reserves on CPU.
theorem existing_key (b : Backend) (overflow : E) (reserve : Rows → Except E Unit)
    (front tail : Rows) (k c : Nat) (lt : ∀ r ∈ front, r.1 < k)
    (gt : ∀ r ∈ tail, k < r.1) :
    insert b overflow reserve (front ++ (k,c) :: tail) k =
      if c + 1 < 2^64 then .ok (front ++ (k,c+1) :: tail) else .error overflow := by
  have ge : ∀ r ∈ (k,c) :: tail, k ≤ r.1 := by
    intro r hr
    rcases List.mem_cons.mp hr with rfl | h
    · exact Nat.le_refl _
    · exact (gt r h).le
  unfold insert
  rw [split_at _ _ _ lt ge]
  by_cases fits : c + 1 < 18446744073709551616 <;> cases b <;>
    simp [update, writes, Except.map, fits]

theorem missing_key (b : Backend) (overflow : E) (reserve : Rows → Except E Unit)
    (front tail : Rows) (k : Nat) (lt : ∀ r ∈ front, r.1 < k)
    (gt : ∀ r ∈ tail, k < r.1) :
    insert b overflow reserve (front ++ tail) k =
      (match b with
       | .cpu32 | .cpu64 => reserve (front ++ tail)
       | .metal | .cuda => .ok () : Except E Unit).map (fun _ => front ++ (k,1) :: tail) := by
  unfold insert
  rw [split_at _ _ _ lt (fun x hx => (gt x hx).le)]
  cases tail with
  | nil => cases reserve (front ++ []) <;> cases b <;> simp only [update, writes] <;> rfl
  | cons r tail =>
    have ne := Nat.ne_of_gt (gt r (by simp))
    cases reserve (front ++ r :: tail) <;> cases b <;>
      simp [update, writes, ne, Except.map]

-- Native None observes the clock first and uses the OLD atomic value.
-- The supplied clock error, process id and atomic linearization are external.
structure Entropy (E : Type) where
  clock : Except E (BitVec 128)
  pid : BitVec 32
  nonce : Word

def seeded (env : Entropy E) (seed : Option Word) (work : Word → Except E A) :
    Except E A × Word :=
  let (allocated, nonce) := allocateSeed env.clock env.pid env.nonce seed
  (allocated.bind work, nonce)

theorem supplied (env : Entropy E) (seed : Word) (work : Word → Except E A) :
    seeded env (some seed) work = (work seed, env.nonce) := rfl

theorem clock_error (e : E) (pid : BitVec 32) (nonce : Word) (work : Word → Except E A) :
    seeded ⟨.error e,pid,nonce⟩ none work = (.error e,nonce) := rfl

theorem nonce_delta : nonceIncrement = 0x9e3779b97f4a7c15 := by decide

theorem omitted (ns : BitVec 128) (pid : BitVec 32) (nonce : Word) (work : Word → Except E A) :
    seeded ⟨.ok ns,pid,nonce⟩ none work =
      (work (ns.setWidth 64 ^^^ (ns >>> 64).setWidth 64 ^^^ nonce.rotateLeft 17 ^^^ pid.setWidth 64),
        nonce + 0x9e3779b97f4a7c15) := by
  simp only [seeded, allocateSeed, nonce_delta, Except.bind]
  rfl

end TrajectoryController
