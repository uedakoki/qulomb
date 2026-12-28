import FrameRows

namespace CompactBoundary
open FrameRows

inductive Gate
  | prefix | layout | crc | frameMetadata | table | reserveSparse | readRows
  | decode | request | reserveDense | zeroFill | writeRows
  | input | producer | translate | array
  | sampleDispatch | compactDispatch | deviceSync | metadataRead | metadataView
  | metadataDecode | rowPrefix | rowsRead | rowsView | rowsDecode | frameEncode
  deriving DecidableEq

def completed (good : Gate → Bool) : List Gate → List Gate
  | [] => []
  | gate :: rest => if good gate then gate :: completed good rest else []

def firstFailure (good : Gate → Bool) (gates : List Gate) : Option Gate :=
  gates.find? (fun gate => !good gate)

theorem first_failed_gate (good : Gate → Bool) (before after : List Gate) (gate : Gate)
    (earlier : ∀ g ∈ before, good g = true) (failed : good gate = false) :
    firstFailure good (before ++ gate :: after) = some gate ∧
      completed good (before ++ gate :: after) = before := by
  induction before with
  | nil => simp [firstFailure, completed, failed]
  | cons g gs ih =>
    have head := earlier g (by simp)
    have tail := ih (fun q h => earlier q (by simp [h]))
    simp [firstFailure, completed, head, firstFailure] at tail ⊢
    exact tail

-- The two passes must use precisely the checked table, not header or CRC bytes.
def littleEndian (bytes : Nat → Nat) (start : Nat) : Nat → Nat
  | 0 => 0
  | width + 1 => bytes start + 256 * littleEndian bytes (start + 1) width

private theorem littleEndian_same (a b : Nat → Nat) (start width : Nat)
    (agree : ∀ i, start ≤ i → i < start + width → a i = b i) :
    littleEndian a start width = littleEndian b start width := by
  induction width generalizing start with
  | zero => rfl
  | succ width ih =>
    simp only [littleEndian]
    rw [agree start (by omega) (by omega), ih (start + 1)]
    intro i low high
    exact agree i (by omega) (by omega)

def readRow (bytes : Nat → Nat) (iw cw row : Nat) : Row :=
  let start := 32 + row * (iw + cw)
  ⟨littleEndian bytes start iw, littleEndian bytes (start + iw) cw⟩

def readRows (bytes : Nat → Nat) (entries iw cw : Nat) : List Row :=
  (List.range entries).map (readRow bytes iw cw)

theorem repeated_read (checked restored : Nat → Nat) (entries iw cw : Nat)
    (agree : ∀ i, 32 ≤ i → i < 32 + entries * (iw + cw) → checked i = restored i) :
    readRows checked entries iw cw = readRows restored entries iw cw := by
  apply List.map_congr_left
  intro r member
  have fits := row_in_table r entries iw cw (List.mem_range.mp member)
  dsimp [readRow]
  congr 1 <;> apply littleEndian_same <;>
    intro i lower upper <;> exact agree i (by omega) (by omega)

private theorem point_sum (keys : List Nat) (key count : Nat) (unique : keys.Nodup) :
    (keys.map (fun i => if i = key then count else 0)).sum =
      if key ∈ keys then count else 0 := by
  induction keys with
  | nil => simp
  | cons head tail ih =>
    have h := List.nodup_cons.mp unique
    by_cases eq : head = key
    · subst head
      simp [h.1, ih h.2]
    · simp [eq, Ne.symm eq, ih h.2]

private theorem sum_add (f g : Nat → Nat) (keys : List Nat) :
    (keys.map (fun i => f i + g i)).sum =
      (keys.map f).sum + (keys.map g).sum := by
  induction keys with
  | nil => rfl
  | cons k ks ih => simp only [List.map_cons, List.sum_cons, ih]; omega

def dense (states : Nat) (rows : List Row) := (List.range states).map fun i => store rows i 0

private theorem sum_zeros (keys : List Nat) : (keys.map (fun _ => (0 : Nat))).sum = 0 := by
  induction keys with
  | nil => rfl
  | cons k ks ih => simp [ih]

theorem dense_conserves (states : Nat) (rows : List Row) (valid : legal states none rows) :
    (dense states rows).sum = mass rows := by
  induction rows with
  | nil => exact sum_zeros (List.range states)
  | cons row tail ih =>
    have head := valid.1 row (by simp)
    have before := List.pairwise_cons.mp valid.2
    have tailValid : legal states none tail :=
      ⟨fun r h => valid.1 r (by simp [h]), before.2⟩
    have absence : (tail.find? fun item => item.key == row.key) = none := by
      apply List.find?_eq_none.mpr
      intro r h
      have hlt := before.1 r h
      simp [Nat.ne_of_gt hlt]
    have zero := dense_recovers_rows tail row.key 0 before.2
    rw [absence] at zero
    simp only [Option.map_none, Option.getD_none] at zero
    have step (i : Nat) :
        store (row :: tail) i 0 =
          (if i = row.key then row.count else 0) + store tail i 0 := by
      by_cases eq : i = row.key
      · subst i
        have good := dense_recovers_rows tail row.key row.count before.2
        rw [absence] at good
        have goodEq : store tail row.key row.count = row.count := by simpa using good
        have accEq : store (row :: tail) row.key 0 = store tail row.key row.count := by simp [store]
        rw [accEq, goodEq, zero]
        simp
      · simp [store, eq, Ne.symm eq]
    simp only [dense, step, sum_add, point_sum _ _ _ List.nodup_range,
      List.mem_range.mpr head.2.1, ite_true, mass, List.map_cons, List.sum_cons]
    exact congrArg (row.count + ·) (ih tailValid)

def publicCount (states : Nat) (rows : List Row) (query : Nat) : Option Nat :=
  if query < states then
    let count := store rows query 0
    if count > 0 then some count else none
  else none

theorem public_exact (states : Nat) (rows : List Row) (valid : legal states none rows) :
    ∀ query, publicCount states rows query = (rows.find? (fun r => r.key == query)).map Row.count := by
  intro query
  rw [publicCount, dense_recovers_rows rows query 0 valid.2]
  cases eq : rows.find? (fun r => r.key == query) with
  | none => simp
  | some r =>
    obtain ⟨positive, bound, _⟩ := valid.1 r (List.mem_of_find?_eq_some eq)
    have key : r.key = query := by simpa using List.find?_some eq
    rw [key] at bound
    simp [bound, positive]

theorem admitted_counts_fit (rows : List Row) (shots : Nat) (total : mass rows = shots)
    (native : shots < 2^32) :
    ∀ row ∈ rows, row.count < 2^32 := by
  suffices h : ∀ row ∈ rows, row.count ≤ mass rows by
    intro row member
    simpa [total] using Nat.lt_of_le_of_lt (h row member) (total.symm ▸ native)
  clear total native shots
  induction rows with
  | nil => simp
  | cons head rest ih =>
    intro row member
    simp only [List.mem_cons] at member
    simp only [mass, List.map_cons, List.sum_cons]
    obtain eq | inTail := member
    · subst row; omega
    · have := ih row inTail
      unfold mass at this
      omega

-- A successful validated table becomes exactly the public sparse function,
-- even though the decoder reruns the reader and the bridge is dense.
theorem successful_boundary (a b : Nat → Nat) (entries iw cw states shots : Nat)
    (agree : ∀ i, 32 ≤ i → i < 32 + entries * (iw + cw) → a i = b i)
    (valid : legal states none (readRows a entries iw cw))
    (total : mass (readRows a entries iw cw) = shots) (native : shots < 2^32) :
    let observed := readRows b entries iw cw
    (dense states observed).sum = shots ∧
      (∀ q, publicCount states observed q =
        ((readRows a entries iw cw).find? (fun r => r.key == q)).map Row.count) ∧
      (∀ r ∈ observed, r.count < 2^32) := by
  dsimp only
  rw [← repeated_read a b entries iw cw agree]
  exact ⟨(dense_conserves _ _ valid).trans total, public_exact _ _ valid,
    admitted_counts_fit _ _ total native⟩

#print axioms repeated_read
#print axioms dense_conserves
#print axioms public_exact
#print axioms admitted_counts_fit
#print axioms successful_boundary

end CompactBoundary
