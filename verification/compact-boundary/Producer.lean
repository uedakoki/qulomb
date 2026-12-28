import Boundary

namespace CompactProducer
open FrameRows

-- The C1 specification is stated on base-256 positional digits, independently
-- of Rust's to_le_bytes, output buffer, iterator, or CRC implementation.
def digits (value : Nat) : Nat → List Nat
  | 0 => []
  | w + 1 => value % 256 :: digits (value / 256) w

def readDigits : List Nat → Nat
  | [] => 0
  | b :: bs => b + 256 * readDigits bs

@[simp] theorem digits_length (v w : Nat) : (digits v w).length = w := by
  induction w generalizing v with
  | zero => rfl
  | succ w ih => simp [digits, ih]

theorem read_digits (v w : Nat) (fits : v < 256 ^ w) : readDigits (digits v w) = v := by
  induction w generalizing v with
  | zero =>
    have hv : v = 0 := by simpa using fits
    subst v
    rfl
  | succ w ih =>
    have hf : v / 256 < 256 ^ w := by
      apply (Nat.div_lt_iff_lt_mul (by decide : 0 < 256)).2
      simpa [Nat.pow_succ] using fits
    simp only [digits, readDigits, ih _ hf]
    exact Nat.mod_add_div v 256

def bytes (xs : List Nat) : Prop := ∀ b ∈ xs, b < 256

theorem digits_read (xs : List Nat) (valid : bytes xs) :
    digits (readDigits xs) xs.length = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx := valid x (by simp)
    have hxs : bytes xs := fun b hb => valid b (by simp [hb])
    simp only [List.length_cons, readDigits, digits, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt hx, Nat.add_mul_div_left _ _ (by decide : 0 < 256),
      Nat.div_eq_of_lt hx, Nat.zero_add, ih hxs]

def writeFields : List (Nat × Nat) → List Nat
  | [] => []
  | (w, v) :: fields => digits v w ++ writeFields fields

def readFields : List Nat → List Nat → List (Nat × Nat)
  | [], _ => []
  | w :: widths, xs => (w, readDigits (xs.take w)) :: readFields widths (xs.drop w)

def valuesFit (fields : List (Nat × Nat)) : Prop :=
  ∀ f ∈ fields, f.2 < 256 ^ f.1

@[simp] theorem write_length (fields : List (Nat × Nat)) :
    (writeFields fields).length = (fields.map Prod.fst).sum := by
  induction fields with
  | nil => rfl
  | cons f fs ih => rcases f with ⟨w, v⟩; simp [writeFields, ih]

theorem read_write (fields : List (Nat × Nat)) (fits : valuesFit fields) :
    readFields (fields.map Prod.fst) (writeFields fields) = fields := by
  induction fields with
  | nil => rfl
  | cons f fs ih =>
    rcases f with ⟨w, v⟩
    have hv := fits (w, v) (by simp)
    have rest : valuesFit fs := fun f hf => fits f (by simp [hf])
    have left : ((digits v w) ++ writeFields fs).take w = digits v w := by
      simpa only [digits_length] using (List.take_left (l₁ := digits v w) (l₂ := writeFields fs))
    have right : ((digits v w) ++ writeFields fs).drop w = writeFields fs := by
      simpa only [digits_length] using (List.drop_left (l₁ := digits v w) (l₂ := writeFields fs))
    simp only [List.map_cons, writeFields, readFields, left, right, read_digits v w hv, ih rest]

theorem write_read (widths xs : List Nat) (size : xs.length = widths.sum) (valid : bytes xs) :
    writeFields (readFields widths xs) = xs := by
  induction widths generalizing xs with
  | nil => exact (List.length_eq_zero_iff.mp size).symm
  | cons w ws ih =>
    have hsize : (xs.take w).length = w := by simp [List.length_take, size]
    have htail : (xs.drop w).length = ws.sum := by simp [List.length_drop, size]
    have hleft : bytes (xs.take w) := fun b h => valid b (List.mem_of_mem_take h)
    have hright : bytes (xs.drop w) := fun b h => valid b (List.mem_of_mem_drop h)
    have hd : digits (readDigits (xs.take w)) w = xs.take w := by
      simpa only [hsize] using digits_read (xs.take w) hleft
    simp only [readFields, writeFields, ih _ htail hright, hd, List.take_append_drop]

def denseRows (start : Nat) : List Nat → List Row
  | [] => []
  | c :: cs => if c = 0 then denseRows (start + 1) cs else ⟨start, c⟩ :: denseRows (start + 1) cs

-- Original basis key, not the ordinal among positive counters.
theorem dense_member (counts : List Nat) (start : Nat) (r : Row) :
    r ∈ denseRows start counts ↔
      ∃ j, counts[j]? = some r.count ∧ r.key = start + j ∧ r.count ≠ 0 := by
  induction counts generalizing start with
  | nil => simp [denseRows]
  | cons c cs ih =>
    constructor
    · intro h
      simp only [denseRows] at h
      by_cases z : c = 0
      · rw [ite_eq_left z, ih] at h
        obtain ⟨i, hc, hk, hp⟩ := h
        exact ⟨i + 1, by simpa using hc, by omega, hp⟩
      · rw [ite_eq_right z, List.mem_cons] at h
        rcases h with h | h
        · subst r; exact ⟨0, by simp, by simp, z⟩
        · obtain ⟨i, hc, hk, hp⟩ := (ih _).1 h
          exact ⟨i + 1, by simpa using hc, by omega, hp⟩
    · rintro ⟨j, hc, hk, hp⟩
      cases j with
      | zero =>
        have ce : c = r.count := by simpa using hc
        have ke : r.key = start := by simpa using hk
        have nz : c ≠ 0 := ce ▸ hp
        simp only [denseRows, ite_eq_right nz, List.mem_cons]
        left
        cases r
        simp_all
      | succ i =>
        have H : r ∈ denseRows (start + 1) cs := (ih _).2 ⟨i, by simpa using hc, by omega, hp⟩
        by_cases z : c = 0 <;> simp [denseRows, z, H]

theorem dense_rows_mass (start : Nat) (counts : List Nat) :
    mass (denseRows start counts) = counts.sum := by
  induction counts generalizing start with
  | nil => rfl
  | cons count tail ih =>
    by_cases zero : count = 0 <;> simp [denseRows, mass, zero, show
      ((denseRows (start+1) tail).map Row.count).sum = tail.sum from ih _]

theorem dense_rows_sorted (start : Nat) (counts : List Nat) :
    (denseRows start counts).Pairwise (fun a b => a.key < b.key) := by
  induction counts generalizing start with
  | nil => simp [denseRows]
  | cons count tail ih =>
    by_cases zero : count = 0
    · simpa [denseRows, zero] using ih (start + 1)
    · simp only [denseRows, ite_eq_right zero, List.pairwise_cons]
      refine ⟨?_, ih _⟩
      intro row member
      obtain ⟨j, _, key, _⟩ := (dense_member tail (start + 1) row).mp member
      change start < row.key
      omega

theorem metal_readback_prefix (capacity rows : Nat) (valid : rows ≤ capacity) :
    8 * rows + 8 * (capacity - rows) = 8 * capacity ∧
      16 + 8 * rows ≤ 16 + 8 * capacity := by omega

abbrev Checksum := List Nat → UInt32

def checksumBytes (checksum : Checksum) (payload : List Nat) : List Nat :=
  digits (checksum payload).toNat 4

def encodeFrame (checksum : Checksum) (fields : List (Nat × Nat)) : List Nat :=
  let payload := writeFields fields
  payload ++ checksumBytes checksum payload

-- Widths come from the previously validated C1 header and its row-count
-- equation. This model starts after that check; it does not pick a layout by
-- guessing which decoding yields a good checksum.
def decodeFrame (checksum : Checksum) (widths raw : List Nat) : Option (List (Nat × Nat)) :=
  let payload := raw.take widths.sum
  if raw.length = widths.sum + 4 ∧ raw.drop widths.sum = checksumBytes checksum payload then
    some (readFields widths payload)
  else none

theorem canonical_decodes (checksum : Checksum) (fields : List (Nat × Nat)) (fits : valuesFit fields) :
    decodeFrame checksum (fields.map Prod.fst) (encodeFrame checksum fields) = some fields := by
  have left : (encodeFrame checksum fields).take (fields.map Prod.fst).sum = writeFields fields := by
    simpa only [encodeFrame, write_length] using
      (List.take_left (l₁ := writeFields fields) (l₂ := checksumBytes checksum (writeFields fields)))
  have right : (encodeFrame checksum fields).drop (fields.map Prod.fst).sum =
      checksumBytes checksum (writeFields fields) := by
    simpa only [encodeFrame, write_length] using
      (List.drop_left (l₁ := writeFields fields) (l₂ := checksumBytes checksum (writeFields fields)))
  have size : (encodeFrame checksum fields).length = (fields.map Prod.fst).sum + 4 := by
    simp [encodeFrame, checksumBytes]
  simp [decodeFrame, left, right, size, read_write _ fits]

theorem accepted_reencodes (checksum : Checksum) (widths raw : List Nat)
    (fields : List (Nat × Nat)) (validBytes : bytes raw)
    (accepted : decodeFrame checksum widths raw = some fields) :
    encodeFrame checksum fields = raw := by
  unfold decodeFrame at accepted
  dsimp only at accepted
  split at accepted
  · rename_i equal
    have fieldsEq : readFields widths (raw.take widths.sum) = fields := Option.some.inj accepted
    have size : (raw.take widths.sum).length = widths.sum := by simp [List.length_take, equal.1]
    have v : bytes (raw.take widths.sum) := fun b h => validBytes b (List.mem_of_mem_take h)
    dsimp only [encodeFrame]
    rw [← fieldsEq, write_read widths _ size v, ← equal.2, List.take_append_drop]
  · contradiction

inductive HeaderField
  | magic | version | headerSize | indexWidth | countWidth | precision | strategy
  | reserved | qubits | entries | shots
  deriving DecidableEq

def header : List HeaderField :=
  [.magic, .version, .headerSize, .indexWidth, .countWidth, .precision, .strategy,
    .reserved, .qubits, .reserved, .entries, .shots]

def headerFieldWidths : HeaderField → Nat
  | .magic => 4
  | .reserved | .qubits => 2
  | .entries | .shots => 8
  | _ => 1

theorem header_length : (header.map headerFieldWidths).sum = 32 := by decide

inductive Column
  | index | count
  deriving DecidableEq

def tableColumns : List Column := [.index, .count]

def canonicalWidth (maximum : Nat) : Nat := if maximum < 2^32 then 4 else 8

theorem value_fits_canonical_width (maximum v : Nat) (bounded : maximum < 2^64)
    (member : v ≤ maximum) : v < 256 ^ canonicalWidth maximum := by
  unfold canonicalWidth
  split <;> omega

def columnValue (col : Column) (row : Row) : Nat :=
  match col with
  | .index => row.key
  | .count => row.count

def serializeRow (columns : List Column) (width : Column → Nat) (row : Row) : List (Nat × Nat) :=
  columns.map fun col => (width col, columnValue col row)

theorem same_index_count (width : Column → Nat) (r : Row) :
    serializeRow tableColumns width r = [(width .index, r.key), (width .count, r.count)] := rfl

def maximum : List Nat → Nat
  | [] => 0
  | n :: ns => max n (maximum ns)

theorem member_le_maximum (v : Nat) (xs : List Nat) (member : v ∈ xs) : v ≤ maximum xs := by
  induction xs with
  | nil => simp at member
  | cons n ns ih =>
    rcases List.mem_cons.mp member with h | h
    · subst n; exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

theorem maximum_lt (xs : List Nat) (limit : Nat) (positive : 0 < limit)
    (bounded : ∀ v ∈ xs, v < limit) : maximum xs < limit := by
  induction xs with
  | nil => exact positive
  | cons n ns ih =>
    exact Nat.max_lt.mpr ⟨bounded n (by simp), ih (fun v h => bounded v (by simp [h]))⟩

def columnWidth (rows : List Row) (col : Column) : Nat :=
  canonicalWidth (maximum (rows.map (columnValue col)))

structure Metadata where
  precision : Nat
  qubits : Nat
  shots : Nat

def headerValue (request : Metadata) (rows : List Row) : HeaderField → Nat
  | .magic => 0x434e4c51
  | .version | .strategy => 1
  | .headerSize => 32
  | .indexWidth => columnWidth rows .index
  | .countWidth => columnWidth rows .count
  | .precision => request.precision
  | .reserved => 0
  | .qubits => request.qubits
  | .entries => rows.length
  | .shots => request.shots

def frameFields (request : Metadata) (rows : List Row) : List (Nat × Nat) :=
  (header.map fun field => (headerFieldWidths field, headerValue request rows field)) ++
    rows.flatMap (serializeRow tableColumns (columnWidth rows))

theorem v1_fields_fit (request : Metadata) (rows : List Row)
    (precision : request.precision = 1 ∨ request.precision = 2)
    (qubits : request.qubits ≤ 63) (rowLimit : rows.length ≤ 2^24) (shotLimit : request.shots < 2^64)
    (rowFit : ∀ row ∈ rows, row.key < 2^64 ∧ row.count < 2^64) :
    valuesFit (frameFields request rows) := by
  intro field member
  rw [frameFields, List.mem_append] at member
  rcases member with head | tail
  · obtain ⟨tag, _, eq⟩ := List.mem_map.mp head
    subst field
    cases tag <;> simp [headerFieldWidths, headerValue, columnWidth, canonicalWidth] <;> (try split) <;> omega
  · obtain ⟨r, hr, has⟩ := List.mem_flatMap.mp tail
    rw [same_index_count] at has
    rcases List.mem_cons.mp has with k | rest
    · subst field
      have hmax := maximum_lt (rows.map (columnValue .index)) (2^64) (by decide) fun v h => by
        obtain ⟨rr, hm, eq⟩ := List.mem_map.mp h
        exact eq ▸ (rowFit rr hm).1
      exact value_fits_canonical_width _ _ hmax
        (member_le_maximum _ _ (List.mem_map.mpr ⟨r, hr, rfl⟩))
    · have k : field = (columnWidth rows .count, r.count) := by simpa using rest
      subst field
      have hmax := maximum_lt (rows.map (columnValue .count)) (2^64) (by decide) fun v h => by
        obtain ⟨rr, hm, eq⟩ := List.mem_map.mp h
        exact eq ▸ (rowFit rr hm).2
      exact value_fits_canonical_width _ _ hmax
        (member_le_maximum _ _ (List.mem_map.mpr ⟨r, hr, rfl⟩))

theorem v1_producer_decodes (checksum : Checksum) (request : Metadata) (rows : List Row)
    (precision : request.precision = 1 ∨ request.precision = 2)
    (qubits : request.qubits ≤ 63) (rowLimit : rows.length ≤ 2^24) (shotLimit : request.shots < 2^64)
    (rowFit : ∀ row ∈ rows, row.key < 2^64 ∧ row.count < 2^64) :
    let fields := frameFields request rows
    decodeFrame checksum (fields.map Prod.fst) (encodeFrame checksum fields) = some fields :=
  canonical_decodes _ _ (v1_fields_fit _ _ precision qubits rowLimit shotLimit rowFit)

def atByte (raw : List Nat) (i : Nat) : Nat := raw[i]?.getD 0

theorem littleEndian_segment (pre part suffix : List Nat) :
    CompactBoundary.littleEndian (atByte (pre ++ part ++ suffix)) pre.length part.length =
      readDigits part := by
  induction part generalizing pre with
  | nil => rfl
  | cons b bs ih =>
    have first : atByte (pre ++ (b :: bs) ++ suffix) pre.length = b := by
      simp only [List.append_assoc, atByte, List.getElem?_append_right (Nat.le_refl _),
        Nat.sub_self, List.cons_append, List.getElem?_cons_zero, Option.getD_some]
    have tail := ih (pre ++ [b])
    simp only [List.length_append, List.length_cons, List.length_nil, Nat.zero_add] at tail
    simp only [List.append_assoc, List.cons_append, List.nil_append] at tail
    simp only [List.length_cons, CompactBoundary.littleEndian, readDigits, first]
    rw [← tail]
    simp only [List.append_assoc, List.cons_append]

def rowBytes (iw cw : Nat) (r : Row) := digits r.key iw ++ digits r.count cw

def tableBytes (iw cw : Nat) (rows : List Row) : List Nat := rows.flatMap (rowBytes iw cw)

@[simp] theorem table_length (iw cw : Nat) (rows : List Row) :
    (tableBytes iw cw rows).length = rows.length * (iw + cw) := by
  induction rows with
  | nil => simp [tableBytes]
  | cons r rest ih =>
    simp [tableBytes, rowBytes, show
      (List.flatMap (rowBytes iw cw) rest).length = rest.length * (iw + cw) from ih, Nat.add_mul,
      Nat.add_comm, Nat.add_assoc]

theorem read_v1_table (pre post : List Nat) (rows : List Row) (iw cw : Nat)
    (headerSize : pre.length = 32)
    (fits : ∀ r ∈ rows, r.key < 256^iw ∧ r.count < 256^cw) :
    CompactBoundary.readRows (atByte (pre ++ tableBytes iw cw rows ++ post)) rows.length iw cw =
      rows := by
  apply List.ext_get
  · simp [CompactBoundary.readRows]
  · intro i left right
    have split : rows = rows.take i ++ rows[i] :: rows.drop (i + 1) := by
      calc
        rows = rows.take i ++ rows.drop i := (List.take_append_drop i rows).symm
        _ = _ := congrArg (rows.take i ++ ·) (List.drop_eq_getElem_cons right)
    have rowFit := fits rows[i] (List.getElem_mem right)
    let before := pre ++ tableBytes iw cw (rows.take i)
    let after := tableBytes iw cw (rows.drop (i + 1)) ++ post
    have wire : pre ++ tableBytes iw cw rows ++ post =
        before ++ digits rows[i].key iw ++ digits rows[i].count cw ++ after := by
      rw [congrArg (tableBytes iw cw) split]
      simp only [tableBytes, List.flatMap_append, List.flatMap_cons, rowBytes, before, after,
        List.append_assoc]
    have off : before.length = 32 + i * (iw + cw) := by
      simp [before, headerSize, List.length_take, Nat.min_eq_left (Nat.le_of_lt right)]
    have off2 : (before ++ digits rows[i].key iw).length = 32 + i * (iw + cw) + iw := by
      simp [off]
    have key := littleEndian_segment before (digits rows[i].key iw)
      (digits rows[i].count cw ++ after)
    have count := littleEndian_segment (before ++ digits rows[i].key iw)
      (digits rows[i].count cw) after
    simp only [off, off2, digits_length, read_digits _ _ rowFit.1,
      read_digits _ _ rowFit.2] at key count
    change (CompactBoundary.readRows (atByte (pre ++ tableBytes iw cw rows ++ post))
      rows.length iw cw)[i]'left = rows[i]
    calc
      _ = CompactBoundary.readRow (atByte (pre ++ tableBytes iw cw rows ++ post)) iw cw i := by
        simp [CompactBoundary.readRows]
      _ = rows[i] := by
        simp only [CompactBoundary.readRow, wire, List.append_assoc] at key count ⊢
        rw [key, count]

theorem write_append (x y : List (Nat × Nat)) :
    writeFields (x ++ y) = writeFields x ++ writeFields y := by
  induction x with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨w, v⟩ := head
    simp [writeFields, ih, List.append_assoc]

private theorem write_table (rows : List Row) (width : Column → Nat) :
    writeFields (rows.flatMap (serializeRow tableColumns width)) =
      tableBytes (width .index) (width .count) rows := by
  induction rows with
  | nil => rfl
  | cons row rs ih =>
    simp [tableBytes, List.flatMap_cons, same_index_count, writeFields, rowBytes,
      show writeFields (List.flatMap (serializeRow tableColumns width) rs) =
        List.flatMap (rowBytes (width .index) (width .count)) rs from ih]

theorem canonical_rows_at_egress (checksum : Checksum) (request : Metadata) (rows : List Row)
    (rowFit : ∀ row ∈ rows, row.key < 2^64 ∧ row.count < 2^64) :
    let raw := encodeFrame checksum (frameFields request rows)
    CompactBoundary.readRows (atByte raw) rows.length (columnWidth rows .index)
      (columnWidth rows .count) = rows := by
  let h := writeFields (header.map fun f => (headerFieldWidths f, headerValue request rows f))
  have length : h.length = 32 := by
    simp [h, header_length, Function.comp_def]
  dsimp only [encodeFrame]
  have body : writeFields (frameFields request rows) =
      h ++ tableBytes (columnWidth rows .index) (columnWidth rows .count) rows := by
    simp [frameFields, write_append, write_table, h]
  rw [body]
  apply read_v1_table _ _ _ _ _ length
  intro r hr
  constructor
  · apply value_fits_canonical_width
    · apply maximum_lt _ _ (by decide)
      intro k hk
      obtain ⟨item, itemMem, eq⟩ := List.mem_map.mp hk
      exact eq ▸ (rowFit item itemMem).1
    · exact member_le_maximum _ _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
  · apply value_fits_canonical_width
    · apply maximum_lt _ _ (by decide)
      intro k hk
      obtain ⟨item, itemMem, eq⟩ := List.mem_map.mp hk
      exact eq ▸ (rowFit item itemMem).2
    · exact member_le_maximum _ _ (List.mem_map.mpr ⟨r, hr, rfl⟩)

theorem canonical_public (checksum : Checksum) (request : Metadata) (rows : List Row)
    (valid : legal (2^request.qubits) none rows) (total : mass rows = request.shots)
    (native : request.shots < 2^32) (qubits : request.qubits ≤ 63) :
    let raw := encodeFrame checksum (frameFields request rows)
    let observed := CompactBoundary.readRows (atByte raw) rows.length
      (columnWidth rows .index) (columnWidth rows .count)
    (CompactBoundary.dense (2^request.qubits) observed).sum = request.shots ∧
      (∀ key, CompactBoundary.publicCount (2^request.qubits) observed key =
        (rows.find? (fun row => row.key == key)).map Row.count) ∧
      (∀ row ∈ observed, row.count < 2^32) := by
  have fits := CompactBoundary.admitted_counts_fit rows request.shots total native
  have rowFit : ∀ r ∈ rows, r.key < 2^64 ∧ r.count < 2^64 := by
    intro r hr
    have hi := (valid.1 r hr).2.1
    have hq := Nat.pow_le_pow_right (n := 2) (by decide) qubits
    have hc := fits r hr
    omega
  dsimp only
  rw [canonical_rows_at_egress checksum request rows rowFit]
  exact ⟨(CompactBoundary.dense_conserves _ _ valid).trans total,
    CompactBoundary.public_exact _ _ valid, fits⟩

#print axioms canonical_rows_at_egress
#print axioms canonical_public

#print axioms read_v1_table

#print axioms v1_producer_decodes
#print axioms canonical_decodes
#print axioms accepted_reencodes
#print axioms read_digits
#print axioms digits_read
#print axioms read_write
#print axioms write_read
#print axioms dense_member
#print axioms metal_readback_prefix

end CompactProducer
