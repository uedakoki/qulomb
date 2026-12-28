namespace ShotBatch

def capacity (shots limit budget fixed perRow allocation member : Nat) : Nat :=
  min (min shots limit) (min ((budget - fixed) / perRow) (allocation / member))

theorem fits_iff {shots limit budget fixed perRow allocation member k : Nat}
    (row : 0 < perRow) (buffer : 0 < member) (positive : 0 < k) :
    k ≤ capacity shots limit budget fixed perRow allocation member ↔
    k ≤ shots ∧ k ≤ limit ∧ fixed + k * perRow ≤ budget ∧ k * member ≤ allocation := by
  simp only [capacity, Nat.le_min, Nat.le_div_iff_mul_le row, Nat.le_div_iff_mul_le buffer]
  have := Nat.mul_pos positive row
  omega

theorem reject_iff {shots limit budget fixed perRow allocation member : Nat}
    (row : 0 < perRow) (buffer : 0 < member) :
    capacity shots limit budget fixed perRow allocation member = 0 ↔
    shots = 0 ∨ limit = 0 ∨ budget < fixed + perRow ∨ allocation < member := by
  have := fits_iff (shots := shots) (limit := limit) (budget := budget)
    (fixed := fixed) (allocation := allocation) row buffer (k := 1) (by decide)
  simp only [Nat.one_mul] at this
  omega

def budgetFor (minimum : Nat) : Option Nat → Nat
  | some free => min (max (free / 2) minimum) free
  | none => minimum

theorem budget_bounds (minimum free : Nat) :
    budgetFor minimum (some free) ≤ free ∧
    (minimum ≤ budgetFor minimum (some free) ↔ minimum ≤ free) ∧
    (2 * minimum ≤ free → budgetFor minimum (some free) = free / 2) := by
  simp only [budgetFor]
  omega

theorem unknown_memory {shots limit fixed perRow allocation member : Nat} (row : 0 < perRow) :
    capacity shots limit (budgetFor (fixed + perRow) none) fixed perRow allocation member ≤ 1 := by
  simp only [capacity, budgetFor, Nat.add_sub_cancel_left, Nat.div_self row]
  omega

theorem aligned_limit {limit alignment bytes : Nat} (positive : 0 < alignment)
    (fits : bytes ≤ limit - limit % alignment) :
    (bytes + alignment - 1) / alignment * alignment ≤ limit := by
  have rounded : limit - limit % alignment = alignment * (limit / alignment) :=
    Nat.sub_eq_of_eq_add (Nat.div_add_mod limit alignment).symm
  have upper : (bytes + alignment - 1) / alignment < limit / alignment + 1 := by
    rw [Nat.div_lt_iff_lt_mul positive, Nat.succ_mul, Nat.mul_comm (limit / alignment)]
    omega
  exact (Nat.le_div_iff_mul_le positive).mp (by omega)

structure Batch where
  start : Nat
  count : Nat

def Batch.indices (b : Batch) : List Nat :=
  (List.range b.count).map fun lane => b.start + lane

def batches (shots cap : Nat) (positive : 0 < cap) (start : Nat) : List Batch :=
  if start < shots then
    let count := min cap (shots - start)
    ⟨start, count⟩ :: batches shots cap positive (start + count)
  else []
termination_by shots - start
decreasing_by omega

theorem partition (shots cap : Nat) (positive : 0 < cap) (start : Nat) :
    (batches shots cap positive start).flatMap Batch.indices =
      List.range' start (shots - start) ∧
    ∀ b ∈ batches shots cap positive start,
      0 < b.count ∧ b.count ≤ cap ∧ b.start + b.count ≤ shots := by
  induction start using batches.induct shots cap positive with
  | case1 start lt count ih =>
    rw [batches, ite_eq_left lt]
    constructor
    · rw [List.flatMap_cons, ih.1]
      rw [Batch.indices, ← List.range'_eq_map_range, List.range'_append_1]
      congr 1
      simp only [count]
      omega
    · intro b mem
      rcases List.mem_cons.mp mem with rfl | tail
      · simp only
        omega
      · exact ih.2 b tail
  | case2 start done => simp [batches, done, Nat.sub_eq_zero_of_le (Nat.le_of_not_lt done)]

theorem issued_fits {shots limit budget fixed perRow allocation member : Nat}
    (row : 0 < perRow) (buffer : 0 < member)
    (positive : 0 < capacity shots limit budget fixed perRow allocation member)
    {b : Batch} (issued : b ∈ batches shots _ positive 0) :
    0 < b.count ∧ b.count ≤ limit ∧ fixed + b.count * perRow ≤ budget ∧
      b.count * member ≤ allocation := by
  have ⟨active, within, _⟩ := (partition shots _ positive 0).2 b issued
  exact ⟨active, ((fits_iff row buffer active).mp within).2⟩

theorem exact_indices (shots cap : Nat) (positive : 0 < cap) :
    (batches shots cap positive 0).flatMap Batch.indices = List.range shots := by
  rw [(partition shots cap positive 0).1, Nat.sub_zero, List.range_eq_range']

theorem rng_index {shots cap : Nat} {positive : 0 < cap} (domain : shots - 1 < 2^32)
    {b : Batch} (issued : b ∈ batches shots cap positive 0)
    {lane : Nat} (active : lane < b.count) :
    b.start + lane < 2^32 ∧ b.start + lane < shots := by
  have := (partition shots cap positive 0).2 b issued
  omega

variable {K : Type} [DecidableEq K]

private theorem sum_lookup (groups : List (List K)) (key : K) :
    (groups.map fun rows => ShotHistogram.lookup key (ShotHistogram.aggregate rows)).sum =
      (groups.flatten.filter (· = key)).length := by
  induction groups with
  | nil => simp
  | cons rows rest ih =>
    rw [List.map_cons, List.sum_cons, ih, ShotHistogram.count_shots, List.flatten_cons,
      List.filter_append, List.length_append]

theorem merged_counts (shots cap : Nat) (positive : 0 < cap) (run : Nat → K) (key : K) :
    let groups := (batches shots cap positive 0).map fun b => b.indices.map run
    (groups.map fun rows => ShotHistogram.lookup key (ShotHistogram.aggregate rows)).sum =
      ShotHistogram.lookup key (ShotHistogram.aggregate ((List.range shots).map run)) := by
  dsimp only
  rw [sum_lookup, ShotHistogram.count_shots, ← List.flatMap_def, ← List.map_flatMap, exact_indices]

theorem count_bound (shots cap : Nat) (positive : 0 < cap) (run : Nat → K) (key : K) :
    let groups := (batches shots cap positive 0).map fun b => b.indices.map run
    (groups.map fun rows => ShotHistogram.lookup key (ShotHistogram.aggregate rows)).sum ≤ shots := by
  dsimp only
  rw [merged_counts, ShotHistogram.count_shots]
  exact Nat.le_trans (List.length_filter_le _ _) (by simp)

def addRow (row : K × Nat) : List (K × Nat) → List (K × Nat)
  | [] => [row]
  | (key, value) :: rest =>
    if key = row.1 then (key, value + row.2) :: rest
    else (key, value) :: addRow row rest

open ShotHistogram

private theorem lookup_add (row : K × Nat) (key : K) (counts : List (K × Nat)) :
    lookup key (addRow row counts) =
      lookup key counts + if row.1 = key then row.2 else 0 := by
  induction counts with
  | nil => simp [addRow, lookup]
  | cons pair tail ih =>
    obtain ⟨seen, value⟩ := pair
    by_cases hit : seen = row.1
    · subst seen
      by_cases query : row.1 = key <;> simp [addRow, lookup, query]
    · by_cases query : seen = key
      · subst key
        simp [addRow, lookup, hit, Ne.symm hit]
      · simp [addRow, lookup, hit, query, ih]

private theorem lookup_absent (key : K) (rows : List (K × Nat))
    (absent : key ∉ rows.map Prod.fst) : lookup key rows = 0 := by
  induction rows with
  | nil => rfl
  | cons row rest ih =>
    obtain ⟨seen, value⟩ := row
    simp only [List.map_cons, List.mem_cons, not_or] at absent
    simp [lookup, Ne.symm absent.1, ih absent.2]

def mergeCounts (counts partialRows : List (K × Nat)) : List (K × Nat) :=
  if counts.isEmpty then partialRows else partialRows.foldl (fun acc row => addRow row acc) counts

theorem merge_lookup (key : K) (counts partialRows : List (K × Nat))
    (unique : (partialRows.map Prod.fst).Nodup) :
    lookup key (mergeCounts counts partialRows) =
      lookup key counts + lookup key partialRows := by
  unfold mergeCounts
  split
  · next empty => simp [List.isEmpty_iff.mp empty, lookup]
  · rename_i nonempty
    clear nonempty
    induction partialRows generalizing counts with
    | nil => simp [lookup]
    | cons row rest ih =>
      obtain ⟨seen, value⟩ := row
      simp only [List.map_cons, List.nodup_cons] at unique
      rw [List.foldl_cons, ih _ unique.2, lookup_add, lookup]
      by_cases matchKey : seen = key
      · subst seen
        simp [lookup_absent key rest unique.1]
      · simp [matchKey]

private theorem add_keys (row : K × Nat) (counts : List (K × Nat)) :
    (addRow row counts).map Prod.fst = (record row.1 counts).map Prod.fst := by
  induction counts with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨seen, value⟩ := pair
    by_cases hit : seen = row.1 <;> simp [record, addRow, hit, ih]

theorem merge_unique (groups : List (List K)) :
    (((groups.map aggregate).foldl mergeCounts []).map Prod.fst).Nodup := by
  have step (counts rows : List (K × Nat)) (ok : (counts.map Prod.fst).Nodup) :
      ((rows.foldl (fun acc row => addRow row acc) counts).map Prod.fst).Nodup := by
    induction rows generalizing counts with
    | nil => exact ok
    | cons row rest ih =>
      apply ih
      rw [add_keys]
      exact record_unique _ _ ok
  have fold (xs : List (List K)) (counts : List (K × Nat)) (ok : (counts.map Prod.fst).Nodup) :
      (((xs.map aggregate).foldl mergeCounts counts).map Prod.fst).Nodup := by
    induction xs generalizing counts with
    | nil => exact ok
    | cons rows rest ih =>
      apply ih
      unfold mergeCounts
      split
      · exact aggregate_unique rows
      · exact step _ _ ok
  exact fold groups [] (by simp)

theorem merge_result (shots cap : Nat) (positive : 0 < cap) (run : Nat → K) (key : K) :
    let groups := (batches shots cap positive 0).map fun b => b.indices.map run
    lookup key ((groups.map aggregate).foldl mergeCounts []) =
      lookup key (aggregate ((List.range shots).map run)) := by
  have fold (groups : List (List K)) (counts : List (K × Nat)) :
      lookup key ((groups.map aggregate).foldl mergeCounts counts) =
        lookup key counts + (groups.map fun rows => lookup key (aggregate rows)).sum := by
    induction groups generalizing counts with
    | nil => simp
    | cons rows rest ih =>
      rw [List.map_cons, List.foldl_cons, ih, merge_lookup _ _ _ (aggregate_unique rows),
        List.map_cons, List.sum_cons, Nat.add_assoc]
  dsimp only
  rw [fold, lookup, Nat.zero_add, merged_counts]

theorem mask_row {n i mask : Nat} (row : Nat) (inside : i < 2^n) (low : mask < 2^n) :
    ((row * 2^n + i) &&& mask) = (i &&& mask) ∧
    ((row * 2^n + i) ||| mask) = row * 2^n + (i ||| mask) := by
  simp only [Nat.add_comm (row * 2^n) i]
  constructor
  · rw [← Nat.mod_eq_of_lt (Nat.and_lt_two_pow (i + row * 2^n) low),
      Nat.and_mod_two_pow, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt inside,
      Nat.mod_eq_of_lt low]
  · rw [← Nat.div_add_mod ((i + row * 2^n) ||| mask) (2^n), Nat.or_div_two_pow,
      Nat.or_mod_two_pow, Nat.add_mul_div_right _ _ (Nat.two_pow_pos n),
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt inside, Nat.mod_eq_of_lt low,
      Nat.div_eq_of_lt inside, Nat.div_eq_of_lt low, Nat.or_zero, Nat.zero_add, Nat.mul_comm]

theorem xor_row {n i mask : Nat} (row : Nat) (inside : i < 2^n) (low : mask < 2^n) :
    ((row * 2^n + i) ^^^ mask) / 2^n = row ∧
    ((row * 2^n + i) ^^^ mask) % 2^n = i ^^^ mask := by
  rw [Nat.xor_div_two_pow, Nat.xor_mod_two_pow, Nat.add_comm (row * 2^n),
    Nat.add_mul_div_right _ _ (Nat.two_pow_pos n), Nat.add_mul_mod_self_right,
    Nat.div_eq_of_lt low, Nat.div_eq_of_lt inside, Nat.mod_eq_of_lt inside,
    Nat.mod_eq_of_lt low, Nat.xor_zero, Nat.zero_add]
  exact ⟨rfl, rfl⟩

def first (stride pair : Nat) := pair / stride * (stride * 2) + pair % stride

private theorem pair_at_stride {stride blocks pair : Nat} (row : Nat)
    (positive : 0 < stride) (valid : pair < blocks * stride) :
    first stride (row * (blocks * stride) + pair) =
      row * (blocks * stride * 2) + first stride pair ∧
    first stride pair + stride < blocks * stride * 2 := by
  constructor
  · rw [first, first, Nat.add_comm (row * _), ← Nat.mul_assoc row blocks stride,
      Nat.add_mul_div_right _ _ positive, Nat.add_mul_mod_self_right, Nat.add_mul,
      Nat.mul_assoc row blocks, Nat.mul_assoc blocks]
    omega
  · have block := (Nat.div_lt_iff_lt_mul positive).mpr valid
    have upper := Nat.mul_le_mul_right (stride * 2) block
    rw [Nat.succ_mul] at upper
    have offset := Nat.mod_lt pair positive
    rw [first, Nat.mul_assoc blocks]
    omega

theorem pair_row {n target pair : Nat} (row : Nat)
    (inside : target < n) (valid : pair < 2^n / 2) :
    let stride := 2^target
    let base := row * 2^n
    let packed := row * (2^n / 2) + pair
    first stride packed = base + first stride pair ∧
    base ≤ first stride packed ∧ first stride packed + stride < base + 2^n := by
  let blocks := 2^(n - (target + 1))
  have width : 2^n = blocks * 2^target * 2 := by
    rw [Nat.mul_assoc, ← Nat.pow_succ]
    unfold blocks
    rw [← Nat.pow_add, Nat.sub_add_cancel inside]
  rw [width, Nat.mul_div_cancel _ (by decide : 0 < 2)] at valid
  have ⟨shift, high⟩ := pair_at_stride row (Nat.two_pow_pos target) valid
  dsimp only
  rw [width, Nat.mul_div_cancel _ (by decide : 0 < 2)]
  omega

#print axioms fits_iff
#print axioms reject_iff
#print axioms budget_bounds
#print axioms unknown_memory
#print axioms aligned_limit
#print axioms partition
#print axioms issued_fits
#print axioms exact_indices
#print axioms rng_index
#print axioms merged_counts
#print axioms count_bound
#print axioms merge_unique
#print axioms merge_result
#print axioms mask_row
#print axioms xor_row
#print axioms pair_row

end ShotBatch
