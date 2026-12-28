namespace FoldedPauli

variable {α : Type} (combine : Nat → Nat → α → α → α)

-- The first two arguments identify the original stride and output lane.
-- No arithmetic laws on combine are required, even across fused layers.
def half (stride : Nat) (v : Nat → α) (i : Nat) : α :=
  combine stride i (v i) (v (i + stride))

def tree : Nat → (Nat → α) → α
  | 0, v => v 0
  | n + 1, v => tree n (half combine (2^n) v)

theorem half_bounds {stride i j : Nat} (hi : i < stride) (hj : j < stride) :
    i + stride < 2 * stride ∧ i + stride ≠ j := by omega

theorem tree_congr (n : Nat) (v w : Nat → α) (heq : ∀ i < 2^n, v i = w i) :
    tree combine n v = tree combine n w := by
  induction n generalizing v w with
  | zero => exact heq 0 (by decide)
  | succ n ih =>
    apply ih
    intro i hi
    rw [Nat.pow_succ] at heq
    simp only [half, heq i (by omega), heq (i + 2^n) (by omega)]

-- Each lane owns the eight sources i + k*m in the active prefix of length 8*m.
def eight (m : Nat) (v : Nat → α) (i : Nat) : α :=
  let leaf := fun k => v (i + m * k)
  let pair := fun k => combine (4*m) (i + m*k) (leaf k) (leaf (k+4))
  let quad := fun k => combine (2*m) (i + m*k) (pair k) (pair (k+2))
  combine m i (quad 0) (quad 1)

theorem eight_bounds {m i k : Nat} (hi : i < m) (hk : k < 8) :
    i + m*k < 8*m := by
  have := Nat.mul_le_mul_left m (show k ≤ 7 by omega)
  omega

theorem eight_disjoint {m i j k l : Nat} (hi : i < m) (hj : j < m)
    (same : i + m*k = j + m*l) : i = j ∧ k = l := by
  have pos : 0 < m := by omega
  have hm := congrArg (· % m) same
  have hd := congrArg (· / m) same
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] at hm
  simp only [Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt hi, Nat.div_eq_of_lt hj,
    Nat.zero_add] at hd
  exact ⟨hm, hd⟩

theorem eight_cover {m x : Nat} (hx : x < 8*m) :
    ∃ i k, i < m ∧ k < 8 ∧ x = i + m*k := by
  have pos : 0 < m := by omega
  exact ⟨x % m, x / m, Nat.mod_lt _ pos, (Nat.div_lt_iff_lt_mul pos).mpr hx,
    (Nat.mod_add_div _ _).symm⟩

theorem eight_layers (n : Nat) (v : Nat → α) :
    tree combine (n+3) v = tree combine n (eight combine (2^n) v) := by
  rw [tree, tree, tree]
  congr 1
  funext i
  simp only [eight, half, Nat.pow_succ]
  simp [Nat.mul_comm 4, Nat.mul_comm 2, Nat.mul_succ, Nat.add_assoc]

-- A fixed-capacity shared block starts at the active width, not its capacity.
theorem shared_limit (n : Nat) : 2^n ≤ 256 ↔ n ≤ 8 :=
  Nat.pow_le_pow_iff_right (a := 2) (m := 8) (by decide)

def shared : Nat → Nat → (Nat → α) → α
  | 0, _, v => v 0
  | fuel + 1, width, v =>
    let stride := width / 2
    if stride = 0 then v 0
    else shared fuel stride (fun i => if i < stride then half combine stride v i else v i)

theorem shared_tree (n fuel : Nat) (v : Nat → α) (fits : n ≤ fuel) :
    shared combine fuel (2^n) v = tree combine n v := by
  induction n generalizing v fuel with
  | zero => cases fuel <;> rfl
  | succ n ih =>
    cases fuel with
    | zero => omega
    | succ fuel =>
      have stride : 2^(n+1) / 2 = 2^n := by rw [Nat.pow_succ]; omega
      simp only [shared, stride, ite_eq_right (Nat.ne_of_gt (Nat.two_pow_pos n)), tree]
      rw [ih _ _ (by omega)]
      apply tree_congr
      intro i hi
      exact ite_eq_left hi

def slot (pitch row i : Nat) := row * pitch + i

theorem slot_bounds {pitch width row i : Nat} (hr : row < width) (hi : i < pitch) :
    slot pitch row i < width * pitch := by
  have bound := Nat.mul_le_mul_right pitch (show row+1 ≤ width from hr)
  rw [Nat.succ_mul] at bound
  unfold slot
  omega

theorem slot_disjoint {pitch r s i j : Nat} (hi : i < pitch) (hj : j < pitch)
    (same : slot pitch r i = slot pitch s j) : r = s ∧ i = j := by
  apply And.symm
  apply eight_disjoint hi hj
  simpa only [slot, Nat.mul_comm r, Nat.mul_comm s, Nat.add_comm i, Nat.add_comm j] using same

def nextSlot (lane m pitch : Nat) : Nat := (lane / m) * pitch + lane % m

theorem active_lane {lane m width pitch : Nat} (live : lane < m * width) (fit : m ≤ pitch) :
    lane / m < width ∧ lane % m < m ∧ nextSlot lane m pitch < width * pitch := by
  have positive : 0 < m := by
    by_cases zero : m = 0
    · simp [zero] at live
    omega
  have row := (Nat.div_lt_iff_lt_mul positive).mpr (by rwa [Nat.mul_comm] at live)
  have column := Nat.mod_lt lane positive
  exact ⟨row, column, slot_bounds row (Nat.lt_of_lt_of_le column fit)⟩

theorem next_slot {row i m width : Nat} (pitch : Nat) (hr : row < width) (hi : i < m) :
    row * m + i < m * width ∧ nextSlot (row * m + i) m pitch = slot pitch row i := by
  refine ⟨by rw [Nat.mul_comm m width]; exact slot_bounds hr hi, ?_⟩
  simp only [nextSlot, Nat.mul_comm row m, Nat.mul_add_div (show 0 < m by omega),
    Nat.mul_add_mod, Nat.div_eq_of_lt hi, Nat.mod_eq_of_lt hi, Nat.add_zero, slot]

def outputSlot (row s0 s1 s2 s3 : Nat) : Nat :=
  if row = 0 then s0 else if row = 1 then s1 else if row = 2 then s2 else s3

theorem output_slot (slots : Nat → Nat) (row : Nat) (active : row < 4) :
    outputSlot row (slots 0) (slots 1) (slots 2) (slots 3) = slots row := by
  have : row = 0 ∨ row = 1 ∨ row = 2 ∨ row = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> rfl

theorem in_place_read {pitch m r s i j k : Nat} (hi : i < m) (hj : j < m)
    (hk : k < 8) (fit : 8*m ≤ pitch)
    (collision : slot pitch r (i + m*k) = slot pitch s j) :
    r = s ∧ i = j ∧ k = 0 := by
  obtain ⟨rows, lanes⟩ := slot_disjoint (Nat.lt_of_lt_of_le (eight_bounds hi hk) fit)
    (by omega) collision
  exact ⟨rows, eight_disjoint (l := 0) hi hj (by simpa using lanes)⟩

-- Every stage writes only the active prefix in each row. Other cells may
-- be stale. The first stage receives per-term leaves instead of scratch.
def stage (pitch m : Nat) (src : Nat → Nat → α) (old : Nat → α) (address : Nat) : α :=
  let i := address % pitch
  if i < m then eight combine m (src (address / pitch)) i else old address

theorem stage_at {pitch m i : Nat} (row : Nat) (src : Nat → Nat → α) (old : Nat → α)
    (hi : i < m) (fit : m ≤ pitch) :
    stage combine pitch m src old (slot pitch row i) = eight combine m (src row) i := by
  have hp : i < pitch := by omega
  simp only [stage, slot, Nat.mul_comm row, Nat.mul_add_mod, Nat.mod_eq_of_lt hp,
    Nat.mul_add_div (show 0 < pitch by omega), Nat.div_eq_of_lt hp, Nat.add_zero, ite_eq_left hi]

def folded (pitch row n : Nat) (data : Nat → α) : α :=
  if n ≤ 8 then shared combine 8 (2^n) (data ∘ slot pitch row)
  else
    let next := stage combine pitch (2^n / 8) (fun r => data ∘ slot pitch r) data
    folded pitch row (n-3) next
termination_by n

private theorem shorter (n : Nat) (enough : 3 ≤ n) : 2^n / 8 = 2^(n-3) := by
  conv => lhs; rw [show n = n-3+3 by omega, Nat.pow_add]
  omega

theorem folded_tree (pitch row n : Nat) (data : Nat → α) (fits : 2^n ≤ pitch) :
    folded combine pitch row n data = tree combine n (data ∘ slot pitch row) := by
  induction n using Nat.strongRecOn generalizing data with
  | ind n ih =>
    rw [folded]
    split
    · exact shared_tree combine _ _ _ ‹_›
    · have fit : 2^(n-3) ≤ pitch :=
        Nat.le_trans (Nat.pow_le_pow_right (by decide) (Nat.sub_le n 3)) fits
      rw [ih _ (by omega) _ fit, shorter n (by omega)]
      apply Eq.trans _ ((eight_layers combine (n-3) (data ∘ slot pitch row)).symm.trans
        (by rw [Nat.sub_add_cancel (by omega)]))
      apply tree_congr
      intro i hi
      exact stage_at combine row _ _ hi fit

-- The first launch computes a group of leaves directly from the state.
-- The result does not depend on scratch contents outside the active row.
theorem first_to_scalar (row n : Nat) (src : Nat → Nat → α) (old : Nat → α) :
    let pitch := 2^(n+3) / 8
    folded combine pitch row n (stage combine pitch pitch src old) =
      tree combine (n+3) (src row) := by
  dsimp only
  rw [shorter (n+3) (by omega), Nat.add_sub_cancel, folded_tree _ _ _ _ _ (Nat.le_refl _),
    eight_layers]
  apply tree_congr
  intro i hi
  exact stage_at combine row _ _ hi (Nat.le_refl _)

variable {β : Type} (flip : β → Nat)

def compatible (mask size : Nat) (jobs : List (β × Nat)) : Prop :=
  size ≤ jobs.length ∧ ∀ job ∈ jobs.take size, flip job.1 = mask

instance (mask size : Nat) (jobs : List (β × Nat)) :
    Decidable (compatible flip mask size jobs) := by
  unfold compatible
  infer_instance

def batchWidth (job : β × Nat) (rest : List (β × Nat)) : Nat :=
  if compatible flip (flip job.1) 4 (job :: rest) then 4
  else if compatible flip (flip job.1) 2 (job :: rest) then 2
  else 1

private theorem width_options (job : β × Nat) (rest : List (β × Nat)) :
    let k := batchWidth flip job rest
    (k = 4 ∨ k = 2 ∨ k = 1) ∧ compatible flip (flip job.1) k (job :: rest) := by
  unfold batchWidth
  split
  · exact ⟨.inl rfl, ‹_›⟩
  split
  · exact ⟨.inr (.inl rfl), ‹_›⟩
  simp [compatible]

def batches : List (β × Nat) → List (List (β × Nat))
  | [] => []
  | job :: rest =>
    let k := batchWidth flip job rest
    (job :: rest).take k :: batches ((job :: rest).drop k)
termination_by jobs => jobs.length
decreasing_by
  have choices := (width_options flip job rest).1
  simp only [List.length_drop]
  simp only [List.length_cons]
  omega

theorem batch_partition (jobs : List (β × Nat)) :
    (batches flip jobs).flatten = jobs ∧
    ∀ batch ∈ batches flip jobs,
      (batch.length = 4 ∨ batch.length = 2 ∨ batch.length = 1) ∧
        ∃ mask, ∀ job ∈ batch, flip job.1 = mask := by
  induction jobs using batches.induct flip with
  | case1 => simp [batches]
  | case2 job rest k ih =>
    rw [batches]
    obtain ⟨choices, fits, masks⟩ := width_options flip job rest
    refine ⟨?_, ?_⟩
    · rw [List.flatten_cons, ih.1, List.take_append_drop]
    intro batch h
    rcases List.mem_cons.mp h with rfl | h
    · rw [List.length_take, Nat.min_eq_left fits]
      exact ⟨choices, _, masks⟩
    · exact ih.2 batch h

theorem original_slots (terms : List β) (sorted : List (β × Nat))
    (perm : sorted.Perm terms.zipIdx) :
    let rows := (batches flip sorted).flatten
    (rows.map Prod.snd).Nodup ∧ (rows.map Prod.snd).Perm (List.range terms.length) ∧
      ∀ job ∈ rows, ∃ h : job.2 < terms.length, job.1 = terms[job.2]'h := by
  dsimp only
  rw [(batch_partition flip sorted).1]
  have positions := perm.map Prod.snd
  rw [List.zipIdx_map_snd, ← List.range_eq_range'] at positions
  refine ⟨positions.nodup_iff.mpr List.nodup_range, positions, ?_⟩
  intro ⟨word, i⟩ h
  obtain ⟨_, bound, eq⟩ := List.mem_zipIdx (perm.mem_iff.mp h)
  exact ⟨by simpa using bound, by simpa using eq⟩

theorem batch_row_result (terms : List β) (sorted : List (β × Nat))
    (perm : sorted.Perm terms.zipIdx) (batch : List (β × Nat))
    (member : batch ∈ batches flip sorted) (row n : Nat) (active : row < batch.length)
    (leaf : β → Nat → α) (old : Nat → α) :
    let pitch := 2^(n+3) / 8
    let src := fun r => leaf (batch[r]?.getD batch[row]).1
    let slots := fun (r : Nat) => (batch[r]?.map Prod.snd).getD 0
    let dest := outputSlot row (slots 0) (slots 1) (slots 2) (slots 3)
    ∃ h : dest < terms.length,
      folded combine pitch row n (stage combine pitch pitch src old) =
        tree combine (n+3) (leaf (terms[dest]'h)) := by
  have present := List.mem_flatten.mpr ⟨batch, member, List.getElem_mem active⟩
  obtain ⟨h, eq⟩ := (original_slots flip terms sorted perm).2.2 _ present
  have widths := ((batch_partition flip sorted).2 batch member).1
  let slots := fun (r : Nat) => (batch[r]?.map Prod.snd).getD 0
  have dest := output_slot slots row (by omega)
  simp only [slots, List.getElem?_eq_getElem active, Option.map_some, Option.getD_some] at dest
  dsimp only
  rw [dest]
  refine ⟨h, ?_⟩
  rw [first_to_scalar]
  simp only [List.getElem?_eq_getElem active, Option.getD_some, eq]

def packed (parity y : Nat) : Nat := parity ||| (y <<< 30)

theorem packed_mask {n source parity y : Nat}
    (width : n ≤ 30) (hs : source < 2^n) (hp : parity < 2^n) (hy : y < 4) :
    packed parity y < 2^32 ∧
    source &&& packed parity y = source &&& parity ∧
    packed parity y >>> 30 = y := by
  unfold packed
  refine ⟨Nat.or_lt_two_pow (Nat.lt_of_lt_of_le hp
    (Nat.pow_le_pow_right (by decide) (by omega))) ?_, ?_, ?_⟩
  · rw [Nat.shiftLeft_eq]
    omega
  · apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_and]
    by_cases high : i ≥ 30
    · have bit := Nat.testBit_lt_two_pow
        (Nat.lt_of_lt_of_le hs (Nat.pow_le_pow_right (by decide) (show n ≤ i by omega)))
      simp [bit]
    · simp [high]
  · apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
    have bit := Nat.testBit_lt_two_pow
      (Nat.lt_of_lt_of_le hp (Nat.pow_le_pow_right (by decide) (show n ≤ 30+i by omega)))
    simp [bit]

end FoldedPauli
