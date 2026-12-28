namespace QuriReverse

variable {C K : Type}

def rows (count dim : Nat) (entries : List C) : List (List C) :=
  (List.range count).map fun i => (entries.drop (i * dim)).take dim

theorem row_entry (count dim i j : Nat) (entries : List C) (hi : i < count) (hj : j < dim) :
    ((rows count dim entries)[i]?.bind fun row => row[j]?) = entries[i * dim + j]? := by
  simp [rows, hi, List.getElem?_drop, hj]

theorem row_major (count dim : Nat) (entries : List C)
    (size : entries.length = count * dim) : (rows count dim entries).flatten = entries := by
  induction count generalizing entries with
  | zero => simp [rows, List.eq_nil_of_length_eq_zero (by simpa using size : entries.length = 0)]
  | succ n ih =>
    rw [Nat.succ_mul] at size
    have tail := ih (entries.drop dim) (by simp [size])
    have shift (i : Nat) : i.succ * dim = dim + i * dim := by rw [Nat.succ_mul, Nat.add_comm]
    simp only [rows, List.range_succ_eq_map, List.map_cons, List.map_map, Function.comp_def,
      Nat.zero_mul, List.drop_zero, List.flatten_cons, shift] at *
    simp only [List.drop_drop] at tail
    rw [tail, List.take_append_drop]

-- A recorded source excludes all catalog fallbacks, even when it mismatches.
def candidates (source : Option K) (catalog : List K) (eligible : K → Bool) : List K :=
  match source with
  | some k => [k]
  | none => catalog.filter eligible

variable [DecidableEq C]

def select (matrix : K → List (List C)) (input : List (List C)) (keys : List K) :=
  keys.find? fun k => decide (matrix k = input)

theorem first_match (matrix : K → List (List C)) (input : List (List C)) (keys : List K) (k : K) :
    select matrix input keys = some k ↔
    matrix k = input ∧ ∃ before after, keys = before ++ k :: after ∧
      ∀ earlier ∈ before, matrix earlier ≠ input := by
  simp [select, List.find?_eq_some_iff_append]

theorem search_failure (matrix : K → List (List C)) (input : List (List C))
    (source : Option K) (catalog : List K) (eligible : K → Bool) :
    select matrix input (candidates source catalog eligible) = none ↔
    match source with
    | some k => matrix k ≠ input
    | none => ∀ k ∈ catalog, eligible k = true → matrix k ≠ input := by
  cases source <;> simp [select, candidates, List.find?_eq_none]

structure MatrixPayload (C : Type) where
  targets : List Nat
  controls : List Nat
  entries : List C
  deriving DecidableEq

variable {N P : Type}

def controlledRecord (m : MatrixPayload C) (matrix : K → List (List C)) (keys : List K) :
    Record N (MatrixPayload C) P :=
  let dim := 2 ^ m.targets.length
  let selected := select matrix (rows dim dim m.entries) keys
  .controlled m (selected.map fun k => { m with entries := (matrix k).flatten })

theorem controlled_result (m : MatrixPayload C) (matrix : K → List (List C)) (keys : List K)
    (size : m.entries.length = 2 ^ m.targets.length * 2 ^ m.targets.length) :
    encode (controlledRecord (N := N) (P := P) m matrix keys) =
      match select matrix (rows (2 ^ m.targets.length) (2 ^ m.targets.length) m.entries) keys with
      | none => .error .unrepresentable
      | some _ => .ok (.controlled m) := by
  unfold controlledRecord
  dsimp only
  cases h : select matrix _ keys with
  | none => rfl
  | some k =>
    have eq := ((first_match matrix _ keys k).mp h).1
    simp [eq, row_major _ _ _ size, encode]

end QuriReverse
