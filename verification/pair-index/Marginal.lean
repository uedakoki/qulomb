namespace Marginal

abbrev Weights := List (Nat × Rat)

def addAt (bins : Nat → Rat) (bin : Nat) (value : Rat) : Nat → Rat :=
  fun query => if query = bin then bins query + value else bins query

def scan (destination : Nat → Nat) (bins : Nat → Rat) (weights : Weights) : Nat → Rat :=
  weights.foldl (fun bins (index, value) => addAt bins (destination index) value) bins

def reference (destination : Nat → Nat) (weights : Weights) (query : Nat) : Rat :=
  ((weights.filter fun x => destination x.1 == query).map Prod.snd).sum

theorem scan_matches (destination : Nat → Nat) (bins : Nat → Rat) (weights : Weights)
    (query : Nat) : scan destination bins weights query = bins query + reference destination weights query := by
  induction weights generalizing bins with
  | nil => simp [scan, reference, Rat.add_zero]
  | cons x xs ih =>
    simp only [scan, List.foldl_cons]
    rw [← scan, ih]
    rcases x with ⟨index, value⟩
    by_cases h : destination index = query
    · simp [addAt, reference, h]; grind
    · simp [addAt, reference, h, Ne.symm h]

theorem source_each_bin (acc probability : Rat) :
    sourceGather acc probability = acc + probability := rfl

theorem pack_lt (source : Nat) (qs : List Nat) : Measurement.pack source qs < 2 ^ qs.length := by
  induction qs with
  | nil => simp [Measurement.pack]
  | cons q qs ih =>
    rw [Measurement.pack, List.length_cons, Nat.pow_succ]
    cases source.testBit q <;> simp <;> omega

theorem outcome_bit (source : Nat) (qs : List Nat) (position : Nat) (h : position < qs.length) :
    (Measurement.pack source qs).testBit position = source.testBit qs[position] :=
  Measurement.packed_bit source qs position h

-- The scatter reference and each independently gathered bin have the same exact sum.
theorem scatter_gather (qs : List Nat) (weights : Weights) (query : Nat) :
    scan (fun source => Measurement.pack source qs) (fun _ => 0) weights query =
      reference (fun source => Measurement.pack source qs) weights query := by
  rw [scan_matches, Rat.zero_add]

theorem reference_reindex (src dst : Nat → Nat) (weights : Weights) (x y : Nat)
    (h : ∀ w ∈ weights, (src w.1 == x) = (dst w.1 == y)) :
    reference src weights x = reference dst weights y := by
  unfold reference
  congr 2
  apply List.filter_congr
  exact h

private theorem sum_decompose (xs : List Nat) (f g : Nat → Rat) :
    (xs.map fun i => f i + g i).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => simp [Rat.add_zero]
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; grind

theorem partition_total (destination : Nat → Nat) (weights : Weights) (queryLimit : Nat)
    (contained : ∀ w ∈ weights, destination w.1 < queryLimit) :
    ((List.range queryLimit).map (reference destination weights)).sum =
      (weights.map Prod.snd).sum := by
  induction weights with
  | nil =>
    have zero (xs : List Nat) : (xs.map (reference destination [])).sum = 0 := by
      induction xs with
      | nil => rfl
      | cons i is ih => simp [reference] at *; simp_all [Rat.add_zero]
    exact zero _
  | cons w ws ih =>
    have tail : ∀ x ∈ ws, destination x.1 < queryLimit := fun x h => contained x (List.mem_cons_of_mem w h)
    have head : destination w.1 < queryLimit := contained w (List.mem_cons_self)
    have hc (i : Nat) : reference destination (w::ws) i =
        (if destination w.1 = i then w.2 else 0) + reference destination ws i := by
      by_cases h : destination w.1 = i <;> simp [reference, h, Rat.zero_add]
    have map_eq : List.map (reference destination (w :: ws)) (List.range queryLimit) =
        (List.range queryLimit).map fun i =>
          (if destination w.1 = i then w.2 else 0) + reference destination ws i := by
      apply List.map_congr_left
      exact fun i _ => hc i
    rw [map_eq, sum_decompose, ih tail]
    simp only [List.map_cons, List.sum_cons]
    congr 1
    have unique (xs : List Nat) (hn : xs.Nodup) :
        (xs.map fun i => if destination w.1 = i then w.2 else 0).sum =
          if destination w.1 ∈ xs then w.2 else 0 := by
      induction xs with
      | nil => simp
      | cons x xs ih =>
        rw [List.nodup_cons] at hn
        simp only [List.map_cons, List.sum_cons, ih hn.2, List.mem_cons]
        by_cases h : destination w.1 = x
        · simp [h, hn.1, Rat.add_zero]
        · simp [h, Rat.zero_add]
    rw [unique _ List.nodup_range]
    simp [head]

#print axioms scan_matches
#print axioms source_each_bin
#print axioms pack_lt
#print axioms scatter_gather
#print axioms reference_reindex
#print axioms partition_total
end Marginal

namespace Marginal

inductive Device where | cpu | metal | cuda | vulkan
  deriving DecidableEq

inductive Refusal where
  | closed | negative | outOfRange (qubit : Nat) | duplicate
  | size | estimatedBytes | actualBytes
  | readback (code : Nat)
  deriving DecidableEq

def orderedSubset (width : Nat) (seen : List Nat) : List Int → Except Refusal (List Nat)
  | [] => .ok []
  | raw :: tail =>
    let q := raw.toNat
    if raw < 0 then .error .negative
    else if width ≤ q then .error (.outOfRange q)
    else if q ∈ seen then .error .duplicate
    else (orderedSubset width (q :: seen) tail).map (q :: ·)

-- The checked Rust shift is represented exactly for q < usize::BITS.
-- A live prepared circuit already has a representable state length; reserve
-- and external resource failures are not part of this input-validation lemma.
def sourceOrderedSubset (width seen : Nat) : List Int → Except Refusal (List Nat)
  | [] => .ok []
  | raw :: tail =>
    let q := raw.toNat
    if raw < 0 then .error .negative
    else if width ≤ q then .error (.outOfRange q)
    else if sourceDuplicate seen q then .error .duplicate
    else (sourceOrderedSubset width (sourceMark seen q) tail).map (q :: ·)

private theorem duplicate_bit (seen q : Nat) :
    sourceDuplicate seen q ↔ seen.testBit q = true := by
  have selected : seen &&& sourceMask q = if seen.testBit q then 2 ^ q else 0 := by
    apply Nat.eq_of_testBit_eq
    intro i
    by_cases h : i = q
    · subst i; cases hb : seen.testBit q <;> simp [sourceMask, hb]
    · simp only [sourceMask, Nat.testBit_and, Nat.testBit_two_pow, Ne.symm h,
        decide_false, Bool.and_false]
      split
      · simp [Ne.symm h]
      · simp
  unfold sourceDuplicate
  rw [selected]
  cases seen.testBit q <;> simp

theorem ordered_subset_from_source (width seen : Nat) (visited : List Nat) (raw : List Int)
    (bits : ∀ q, seen.testBit q = true ↔ q ∈ visited) :
    sourceOrderedSubset width seen raw = orderedSubset width visited raw := by
  induction raw generalizing seen visited with
  | nil => rfl
  | cons a tail ih =>
    have same := (duplicate_bit seen a.toNat).trans (bits a.toNat)
    have marked (q : Nat) : (sourceMark seen a.toNat).testBit q = true ↔
        q ∈ a.toNat :: visited := by
      simp only [sourceMark, sourceMask, Nat.testBit_or, Nat.testBit_two_pow,
        Bool.or_eq_true, decide_eq_true_eq, bits, List.mem_cons]
      constructor
      · rintro (old | hit)
        · exact Or.inr old
        · exact Or.inl hit.symm
      · rintro (hit | old)
        · exact Or.inr hit.symm
        · exact Or.inl old
    simp only [sourceOrderedSubset, orderedSubset]
    split
    · rfl
    split
    · rfl
    by_cases duplicate : a.toNat ∈ visited
    · simp [same, duplicate]
    · simp [same, duplicate, ih _ _ marked]

private theorem source_subset (width : Nat) (raw : List Int) :
    sourceOrderedSubset width 0 raw = orderedSubset width [] raw := by
  apply ordered_subset_from_source
  simp

theorem accepted_subset_keeps_positions (width : Nat) (seen : List Nat)
    (raw : List Int) (qs : List Nat) (valid : orderedSubset width seen raw = .ok qs) :
    qs = raw.map Int.toNat := by
  induction raw generalizing seen qs with
  | nil => simpa [orderedSubset] using valid.symm
  | cons q tail ih =>
    by_cases negative : q < 0
    · simp [orderedSubset, negative] at valid
    by_cases bound : width ≤ q.toNat
    · simp [orderedSubset, negative, bound] at valid
    by_cases duplicate : q.toNat ∈ seen
    · simp [orderedSubset, negative, bound, duplicate] at valid
    cases rest : orderedSubset width (q.toNat :: seen) tail with
    | error e => simp [orderedSubset, negative, bound, duplicate, rest, Except.map] at valid
    | ok xs =>
      simp [orderedSubset, negative, bound, duplicate, rest, Except.map] at valid
      simp [← valid, ih (q.toNat :: seen) xs rest]

def carry (add : Rat → Rat → Rat) (n : Nat) (x : Rat) : List Rat → List Rat
  | [] => [x]
  | y :: ys => if n % 2 = 1 then carry add (n / 2) (add x y) ys else x :: y :: ys

def pairwise (add : Rat → Rat → Rat) : Nat → List Rat → List Rat → List Rat
  | _, blocks, [] => blocks
  | n, blocks, x :: xs => pairwise add (n + 1) (carry add n x blocks) xs

private def occupied (n : Nat) : Nat :=
  if n = 0 then 0 else n % 2 + occupied (n / 2)
termination_by n

private theorem carry_length (add : Rat → Rat → Rat) (n : Nat) (x : Rat) (blocks : List Rat)
    (valid : blocks.length = occupied n) :
    (carry add n x blocks).length = occupied (n + 1) := by
  induction blocks generalizing n x with
  | nil =>
    rw [occupied] at valid
    simp only [List.length_nil] at valid
    rw [carry, List.length_singleton, occupied, ite_eq_right (by omega)]
    split at valid
    · subst n; simp [occupied]
    · rw [show (n + 1) / 2 = n / 2 by omega]; omega
  | cons y ys ih =>
    rw [occupied, ite_eq_right (by intro h; simp [h] at valid)] at valid
    simp only [List.length_cons] at valid
    rw [occupied, ite_eq_right (by omega), carry]
    split
    · rw [ih (n / 2) (add x y) (by omega), show (n + 1) / 2 = n / 2 + 1 by omega]
      omega
    · rw [show (n + 1) / 2 = n / 2 by omega]
      simp only [List.length_cons]
      omega

private theorem pairwise_length (add : Rat → Rat → Rat) (n : Nat) (blocks xs : List Rat)
    (valid : blocks.length = occupied n) :
    (pairwise add n blocks xs).length = occupied (n + xs.length) := by
  induction xs generalizing n blocks with
  | nil => simpa [pairwise] using valid
  | cons x xs ih =>
    rw [pairwise, ih _ _ (carry_length add n x blocks valid), List.length_cons,
      show n + 1 + xs.length = n + (xs.length + 1) by omega]

theorem gpu_completion (add : Rat → Rat → Rat) (xs : List Rat) (k : Nat)
    (size : xs.length = 2 ^ k) : ∃ value, pairwise add 0 [] xs = [value] := by
  have one : occupied (2 ^ k) = 1 := by
    clear size
    induction k with
    | zero => simp [occupied]
    | succ k ih =>
      rw [Nat.pow_succ, occupied, ite_eq_right (by have := Nat.two_pow_pos k; omega),
        Nat.mul_mod_left, Nat.mul_div_cancel _ (by decide : 0 < 2), ih]
  have h := pairwise_length add 0 [] xs (by simp [occupied])
  rw [size, Nat.zero_add, one] at h
  exact List.length_eq_one_iff.mp h

private theorem carry_mass (n : Nat) (x : Rat) (blocks : List Rat) :
    (carry (· + ·) n x blocks).sum = x + blocks.sum := by
  induction blocks generalizing n x with
  | nil => simp [carry]
  | cons y ys ih =>
    rw [carry]
    split <;> simp [ih, Rat.add_assoc]

theorem pairwise_mass (n : Nat) (blocks xs : List Rat) :
    (pairwise (· + ·) n blocks xs).sum = blocks.sum + xs.sum := by
  induction xs generalizing n blocks with
  | nil => simp [pairwise, Rat.add_zero]
  | cons x xs ih => simp only [pairwise, ih, carry_mass, List.sum_cons]; grind

theorem gpu_single_block (xs : List Rat) (k : Nat) (size : xs.length = 2 ^ k) :
    pairwise (· + ·) 0 [] xs = [xs.sum] := by
  obtain ⟨value, done⟩ := gpu_completion (· + ·) xs k size
  have h := pairwise_mass 0 [] xs
  rw [done] at h
  simp only [List.sum_cons, List.sum_nil, Rat.add_zero, Rat.zero_add] at h
  exact h ▸ done

private theorem charge_bound (add : Rat → Rat → Rat) (charge : Rat → Rat)
    (step : ∀ x y, charge (add x y) ≤ charge x + charge y)
    (n : Nat) (blocks xs : List Rat) :
    ((pairwise add n blocks xs).map charge).sum ≤
      (blocks.map charge).sum + (xs.map charge).sum := by
  have insert (k : Nat) (x : Rat) (bs : List Rat) :
      ((carry add k x bs).map charge).sum ≤ charge x + (bs.map charge).sum := by
    induction bs generalizing k x with
    | nil => simp [carry]
    | cons y ys ih =>
      rw [carry]
      split
      · have := ih (k / 2) (add x y)
        have localBound := step x y
        simp only [List.map_cons, List.sum_cons]
        grind
      · simp
  induction xs generalizing n blocks with
  | nil => simp [pairwise, Rat.add_zero]
  | cons x xs ih =>
    rw [pairwise]
    have := ih (n + 1) (carry add n x blocks)
    have inserted := insert n x blocks
    simp only [List.map_cons, List.sum_cons]
    grind

theorem gpu_roundoff (add : Rat → Rat → Rat) (ε : Rat)
    (localError : ∀ x y, -ε ≤ add x y - (x + y) ∧ add x y - (x + y) ≤ ε)
    (xs : List Rat) (k : Nat) (size : xs.length = 2 ^ k) :
    let budget := (xs.length : Rat) * ε - ε
    ∃ value, pairwise add 0 [] xs = [value] ∧
      -budget ≤ value - xs.sum ∧ value - xs.sum ≤ budget := by
  obtain ⟨value, done⟩ := gpu_completion add xs k size
  refine ⟨value, done, ?_⟩
  have bound (sign : Rat) (h : sign = 1 ∨ sign = -1) :
      sign * value + ε ≤ sign * xs.sum + (xs.length : Rat) * ε := by
    have total (ys : List Rat) :
        (ys.map (fun x => sign * x + ε)).sum = sign * ys.sum + (ys.length : Rat) * ε := by
      induction ys with
      | nil => simp [Rat.add_zero]
      | cons y ys ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Rat.natCast_add]
        grind
    have limit := charge_bound add (fun x => sign * x + ε)
      (by intro x y; have := localError x y; rcases h with rfl | rfl <;> grind) 0 [] xs
    rw [done, total xs] at limit
    simpa [Rat.add_zero, Rat.zero_add] using limit
  have upper := bound 1 (.inl rfl)
  have lower := bound (-1) (.inr rfl)
  grind

#print axioms gpu_single_block
#print axioms pairwise_mass
#print axioms gpu_roundoff

def binWeights (qs : List Nat) (weights : Weights) (query : Nat) : List Rat :=
  (weights.filter fun x => Measurement.pack x.1 qs == query).map Prod.snd

def gatherBin (qs : List Nat) (weights : Weights) (query : Nat) : Rat :=
  (binWeights qs weights query).foldl sourceGather 0

def gpuBin (qs : List Nat) (weights : Weights) (query : Nat) : Rat :=
  (pairwise (· + ·) 0 [] (binWeights qs weights query)).sum

def cpuBin (qs : List Nat) := gatherBin (sourceCpuSubset qs)
def metalBin (qs : List Nat) := gpuBin (sourceMetalSubset qs)

private theorem gather_reference (qs : List Nat) (weights : Weights) (i : Nat) :
    gatherBin qs weights i = reference (fun b => Measurement.pack b qs) weights i := by
  have accumulate (xs : List Rat) (acc : Rat) :
      xs.foldl sourceGather acc = acc + xs.sum := by
    induction xs generalizing acc with
    | nil => simp [Rat.add_zero]
    | cons x xs ih => simp only [List.foldl_cons, ih, List.sum_cons, sourceGather]; grind
  simp [gatherBin, binWeights, accumulate, reference, Rat.zero_add]

theorem cpu_bin_from_source (qs : List Nat) (weights : Weights) (i : Nat) :
    cpuBin qs weights i = reference (fun b => Measurement.pack b qs) weights i :=
  gather_reference qs weights i

theorem gpu_bin_from_source (qs : List Nat) (weights : Weights) (i : Nat) :
    gpuBin qs weights i = reference (fun b => Measurement.pack b qs) weights i := by
  simp [gpuBin, pairwise_mass, Rat.zero_add, binWeights, reference]

theorem metal_bin_from_source (qs : List Nat) (weights : Weights) (i : Nat) :
    metalBin qs weights i = reference (fun b => Measurement.pack b qs) weights i :=
  gpu_bin_from_source qs weights i

structure PreparedMarginal where
  width : Nat
  device : Device
  -- The two retained planes supply these basis masses in their own order.
  -- The reduction/rounding/transport boundary must preserve that association.
  masses : Weights

-- Raw mathematical projection, including at [] where it sums all masses.
def fromOwner (owner : PreparedMarginal) (qs : List Nat) : List Rat :=
  let bins := List.range (2 ^ qs.length)
  match owner.device with
  | .cpu => bins.map (cpuBin qs owner.masses)
  | .metal => bins.map (metalBin qs owner.masses)
  | .cuda | .vulkan => bins.map (gpuBin (sourceGpuSubset qs) owner.masses)

-- The callback represents CPU result allocation or GPU allocation/launch/
-- synchronization/readback of these bins from this same owner. It cannot
-- supply the bin values. Native floating-point and ABI are separate premises.
def preparedMarginal (limit : Nat) (old : PreparedAccounting.Counters)
    (owner : Option PreparedMarginal) (head : Int) (tail : List Int)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit)
    (precision : PreparedAccounting.Precision := .f32) :
    PreparedAccounting.Counters × Except Refusal (List Rat) :=
  match owner with
  | none => (old, .error .closed)
  | some state =>
    match sourceOrderedSubset state.width 0 (head :: tail) with
    | .error e => (old, .error e)
    | .ok qs =>
      let n := 2 ^ qs.length
      if limit < precision.bytes * n then (old, .error .size)
      else if limit < old.estimate + precision.bytes * n then (old, .error .estimatedBytes)
      else if limit < old.actual + precision.bytes * n then (old, .error .actualBytes)
      else
        match produce state qs with
        | .error e => (old, .error e)
        | .ok () => ((PreparedAccounting.step limit old ⟨n, true⟩ precision).1, .ok (fromOwner state qs))

-- Measuring no qubits has exactly one outcome, the empty bit string.
def emptyDistribution : List Rat := [1]

-- The CPU reservation and the GPU launch/readback can still fail.
def preparedEmpty (limit : Nat) (old : PreparedAccounting.Counters)
    (owner : Option PreparedMarginal)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit)
    (precision : PreparedAccounting.Precision := .f32) :
    PreparedAccounting.Counters × Except Refusal (List Rat) :=
  match owner with
  | none => (old, .error .closed)
  | some state =>
    let n := 2 ^ ([] : List Nat).length
    if limit < precision.bytes * n then (old, .error .size)
    else if limit < old.estimate + precision.bytes * n then (old, .error .estimatedBytes)
    else if limit < old.actual + precision.bytes * n then (old, .error .actualBytes)
    else
      let received := match state.device with
        | .cpu => (produce state []).map fun _ => sourceCpuEmpty
        | .metal => (produce state []).map fun _ => sourceMetalEmpty
        | .cuda | .vulkan => (produce state []).map fun _ => sourceGpuEmpty
      match received with
      | .error e => (old, .error e)
      | .ok value => ((PreparedAccounting.step limit old ⟨n, true⟩ precision).1, .ok [value])

theorem prepared_empty_outcome (precision : PreparedAccounting.Precision)
    (limit : Nat) (old : PreparedAccounting.Counters)
    (owner : Option PreparedMarginal)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit) :
    preparedEmpty limit old owner produce precision =
      match owner with
      | none => (old, .error .closed)
      | some state =>
        if limit < precision.bytes then (old, .error .size)
        else if limit < old.estimate + precision.bytes then (old, .error .estimatedBytes)
        else if limit < old.actual + precision.bytes then (old, .error .actualBytes)
        else match produce state [] with
          | .error e => (old, .error e)
          | .ok () => (⟨old.estimate + precision.bytes, old.actual + precision.bytes⟩, .ok emptyDistribution) := by
  cases owner with
  | none => rfl
  | some state =>
    simp only [preparedEmpty, List.length_nil, Nat.pow_zero, Nat.mul_one]
    split
    · rfl
    split
    · rfl
    split
    · rfl
    cases state.device <;> cases produce state [] <;>
      simp_all [Except.map, PreparedAccounting.step, emptyDistribution, sourceCpuEmpty,
        sourceMetalEmpty, sourceGpuEmpty]

#print axioms prepared_empty_outcome

-- Equality of the full ordered scan keeps the first typed input refusal.
-- The early return publishes no bins and does not charge this owner.
theorem prepared_invalid_subset (precision : PreparedAccounting.Precision)
    (limit : Nat) (old : PreparedAccounting.Counters)
    (state : PreparedMarginal) (head : Int) (tail : List Int)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit) (reason : Refusal)
    (invalid : orderedSubset state.width [] (head :: tail) = .error reason) :
    preparedMarginal limit old (some state) head tail produce precision = (old, .error reason) := by
  simp [preparedMarginal, source_subset, invalid]

theorem prepared_error_preserves_counters (precision : PreparedAccounting.Precision)
    (limit : Nat) (old : PreparedAccounting.Counters)
    (owner : Option PreparedMarginal) (head : Int) (tail : List Int)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit) (e : Refusal)
    (failed : (preparedMarginal limit old owner head tail produce precision).2 = .error e) :
    (preparedMarginal limit old owner head tail produce precision).1 = old := by
  cases owner with
  | none => rfl
  | some state =>
    cases admission : orderedSubset state.width [] (head :: tail) with
    | error e => simp [preparedMarginal, source_subset, admission]
    | ok qs =>
      by_cases size : limit < precision.bytes * 2 ^ qs.length
      · simp [preparedMarginal, source_subset, admission, size]
      by_cases est : limit < old.estimate + precision.bytes * 2 ^ qs.length
      · simp [preparedMarginal, source_subset, admission, size, est]
      by_cases act : limit < old.actual + precision.bytes * 2 ^ qs.length
      · simp [preparedMarginal, source_subset, admission, size, est, act]
      cases read : produce state qs with
      | error fault =>
        simp only [preparedMarginal, source_subset, admission, ite_eq_right size, ite_eq_right est, ite_eq_right act, read]
      | ok receipt =>
        cases receipt
        simp only [preparedMarginal, source_subset, admission, ite_eq_right size, ite_eq_right est, ite_eq_right act, read,
          reduceCtorEq] at failed

theorem prepared_marginal_bins (state : PreparedMarginal) (qs : List Nat) :
    fromOwner state qs =
      (List.range (2 ^ qs.length)).map (reference (fun b => Measurement.pack b qs) state.masses) := by
  unfold fromOwner
  cases state.device <;> simp [cpu_bin_from_source, metal_bin_from_source, sourceGpuSubset, gpu_bin_from_source]

theorem prepared_failure_same_owner (precision : PreparedAccounting.Precision)
    (limit : Nat) (old : PreparedAccounting.Counters)
    (state : PreparedMarginal) (head : Int) (tail : List Int) (qs : List Nat)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit)
    (e : Refusal) (failed : produce state qs = .error e)
    (valid : orderedSubset state.width [] (head :: tail) = .ok qs)
    (size : precision.bytes * 2 ^ qs.length ≤ limit)
    (estimate : old.estimate + precision.bytes * 2 ^ qs.length ≤ limit)
    (actual : old.actual + precision.bytes * 2 ^ qs.length ≤ limit) :
    preparedMarginal limit old (some state) head tail produce precision = (old, .error e) := by
  simp [preparedMarginal, source_subset, failed, valid, Nat.not_lt.mpr size, Nat.not_lt.mpr estimate,
    Nat.not_lt.mpr actual]

theorem prepared_success_same_owner (precision : PreparedAccounting.Precision)
    (limit : Nat) (old : PreparedAccounting.Counters)
    (state : PreparedMarginal) (head : Int) (tail : List Int) (qs : List Nat)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit)
    (valid : orderedSubset state.width [] (head :: tail) = .ok qs)
    (size : precision.bytes * 2 ^ qs.length ≤ limit)
    (estimate : old.estimate + precision.bytes * 2 ^ qs.length ≤ limit)
    (actual : old.actual + precision.bytes * 2 ^ qs.length ≤ limit)
    (completed : produce state qs = .ok ()) :
    preparedMarginal limit old (some state) head tail produce precision =
      (⟨old.estimate + precision.bytes * 2 ^ qs.length, old.actual + precision.bytes * 2 ^ qs.length⟩,
        .ok ((List.range (2 ^ qs.length)).map
          (reference (fun b => Measurement.pack b qs) state.masses))) := by
  have nsz := Nat.not_lt.mpr size
  have nes := Nat.not_lt.mpr estimate
  have nac := Nat.not_lt.mpr actual
  simp only [preparedMarginal, source_subset, valid, ite_eq_right nsz, ite_eq_right nes, ite_eq_right nac,
    completed, PreparedAccounting.step, size, estimate, actual, and_self, ite_true, prepared_marginal_bins]

#print axioms ordered_subset_from_source
#print axioms prepared_invalid_subset
#print axioms accepted_subset_keeps_positions
#print axioms cpu_bin_from_source
#print axioms metal_bin_from_source
#print axioms prepared_error_preserves_counters
#print axioms prepared_marginal_bins
#print axioms prepared_success_same_owner
#print axioms prepared_failure_same_owner

end Marginal

namespace Marginal

-- Independent nonempty Born weights: components at the same original
-- basis index give its squared complex norm. Arithmetic here is exact on
-- decoded stored values, not an IEEE or libm guarantee.
def basisMasses (next : Nat) : List Rat → List Rat → Weights
  | r :: rs, i :: is => (next, r * r + i * i) :: basisMasses (next + 1) rs is
  | _, _ => []

def sourceCpuWeights (next : Nat) (real imag : List Rat) : Weights :=
  ((sourceCpuPairs real imag).zipIdx next).map
    (fun ((re, im), basis) => (basis, sourceCpuMass re im))

theorem cpu_retained_basis (next : Nat) (real imag : List Rat) :
    sourceCpuWeights next real imag = basisMasses next real imag := by
  have pairs : sourceCpuPairs real imag = real.zip imag := rfl
  simp only [sourceCpuWeights, pairs]
  clear pairs
  induction real generalizing next imag with
  | nil => cases imag <;> rfl
  | cons r rs ih =>
    cases imag with
    | nil => rfl
    | cons i is =>
      simp [List.zipIdx_cons, basisMasses, sourceCpuMass]
      simpa only [sourceCpuMass] using ih (next + 1) is

-- A precision tag names the actual storage representation returned by
-- StateVector.parts, not a request to reinterpret the other precision.
inductive CpuPlanes where
  | f32 (real imag : List Rat)
  | f64 (real imag : List Rat)

def CpuPlanes.planes : CpuPlanes → List Rat × List Rat
  | .f32 re im | .f64 re im => (re, im)

def CpuPlanes.precision : CpuPlanes → PreparedAccounting.Precision
  | .f32 .. => .f32
  | .f64 .. => .f64

def cpuOwner (width : Nat) (planes : CpuPlanes) : PreparedMarginal :=
  match planes with
  | .f32 re im | .f64 re im => ⟨width, .cpu, sourceCpuWeights 0 re im⟩

theorem cpu_owner_covers_full_basis (width : Nat) (owner : CpuPlanes)
    (shape : owner.planes.1.length = 2 ^ width ∧ owner.planes.2.length = 2 ^ width) :
    (cpuOwner width owner).masses.length = 2 ^ width := by
  cases owner <;> simp_all [CpuPlanes.planes, cpuOwner, sourceCpuWeights, sourceCpuPairs]

abbrev PrivateCpuPayload := List Rat × Rat × Nat × Nat × Nat

-- Argument conversion runs before the core. PyO3's Result conversion and
-- the private tuple handoff can fail after the successful core charge.
-- The late handoff cannot produce a substitute list of probabilities.
def privateCpuMarginal (limit width : Nat) (old : PreparedAccounting.Counters)
    (owner : Option CpuPlanes) (parsed : Except F (Int × List Int))
    (reserve : PreparedMarginal → List Nat → Except Refusal Unit) (translate : Refusal → F)
    (handoff : PrivateCpuPayload → Except F Unit) :
    PreparedAccounting.Counters × Except F PrivateCpuPayload :=
  match parsed with
  | .error e => (old, .error e)
  | .ok (head, tail) =>
    let (charged, reduced) := preparedMarginal limit old (owner.map (cpuOwner width)) head tail reserve
      ((owner.map CpuPlanes.precision).getD .f32)
    (charged, match reduced with
      | .error e => .error (translate e)
      | .ok values =>
        let payload := sourceCpuPrivatePayload values
        (handoff payload).map (fun _ => payload))

-- The ordered bins depend on the same retained f32/f64 planes, not on a
-- callback supplying weights. Late failure keeps the native charge.
theorem cpu_private_nonempty_born (limit width : Nat) (old : PreparedAccounting.Counters)
    (owner : CpuPlanes) (head : Int) (tail : List Int) (qs : List Nat)
    (reserve : PreparedMarginal → List Nat → Except Refusal Unit) (translate : Refusal → F)
    (handoff : PrivateCpuPayload → Except F Unit)
    (valid : orderedSubset width [] (head :: tail) = .ok qs)
    (size : owner.precision.bytes * 2 ^ qs.length ≤ limit)
    (estimate : old.estimate + owner.precision.bytes * 2 ^ qs.length ≤ limit)
    (actual : old.actual + owner.precision.bytes * 2 ^ qs.length ≤ limit)
    (completed : reserve (cpuOwner width owner) qs = .ok ()) :
    let re := owner.planes.1
    let im := owner.planes.2
    let bins := (List.range (2 ^ qs.length)).map
      (reference (fun i => Measurement.pack i qs) (basisMasses 0 re im))
    privateCpuMarginal limit width old (some owner) (.ok (head, tail)) reserve translate handoff =
      (⟨old.estimate + owner.precision.bytes * 2 ^ qs.length, old.actual + owner.precision.bytes * 2 ^ qs.length⟩,
        (handoff (bins, 0, 0, 0, 0)).map (fun _ => (bins, 0, 0, 0, 0))) := by
  have widthSame : (cpuOwner width owner).width = width := by cases owner <;> rfl
  have observed := prepared_success_same_owner owner.precision limit old (cpuOwner width owner) head tail qs
    reserve (by simpa only [widthSame] using valid) size estimate actual completed
  have weights : (cpuOwner width owner).masses =
      basisMasses 0 owner.planes.1 owner.planes.2 := by
    cases owner <;> exact cpu_retained_basis _ _ _
  rw [weights] at observed
  simp only [privateCpuMarginal, Option.map_some, Option.getD_some, observed, sourceCpuPrivatePayload]

theorem cpu_private_first_native_refusal (limit width : Nat) (old : PreparedAccounting.Counters)
    (owner : Option CpuPlanes) (head : Int) (tail : List Int)
    (reserve : PreparedMarginal → List Nat → Except Refusal Unit) (translate : Refusal → F)
    (handoff : PrivateCpuPayload → Except F Unit) (first : Refusal)
    (failed : (preparedMarginal limit old (owner.map (cpuOwner width)) head tail reserve ((owner.map CpuPlanes.precision).getD .f32)).2 =
      .error first) :
    privateCpuMarginal limit width old owner (.ok (head, tail)) reserve translate handoff =
      (old, .error (translate first)) := by
  have unchanged := prepared_error_preserves_counters ((owner.map CpuPlanes.precision).getD .f32) limit old (owner.map (cpuOwner width))
    head tail reserve first failed
  rcases ran : preparedMarginal limit old (owner.map (cpuOwner width)) head tail reserve
      ((owner.map CpuPlanes.precision).getD .f32) with
    ⟨charged, reduced⟩
  simp only [ran] at unchanged failed
  simp [privateCpuMarginal, ran, unchanged, failed]

-- A normal consumer requires the whole ordered payload or the actual
-- measured handoff error, not merely that some vector/error is returned.
example (limit width : Nat) (old : PreparedAccounting.Counters)
    (owner : CpuPlanes) (head : Int) (tail : List Int) (qs : List Nat)
    (reserve : PreparedMarginal → List Nat → Except Refusal Unit) (translate : Refusal → F)
    (handoff : PrivateCpuPayload → Except F Unit)
    (valid : orderedSubset width [] (head :: tail) = .ok qs)
    (size : owner.precision.bytes * 2 ^ qs.length ≤ limit)
    (estimated : old.estimate + owner.precision.bytes * 2 ^ qs.length ≤ limit)
    (actual : old.actual + owner.precision.bytes * 2 ^ qs.length ≤ limit)
    (done : reserve (cpuOwner width owner) qs = .ok ()) :
    let basis := basisMasses 0 owner.planes.1 owner.planes.2
    let bins := (List.range (2 ^ qs.length)).map
      (reference (fun i => Measurement.pack i qs) basis)
    let charge := owner.precision.bytes * 2 ^ qs.length
    privateCpuMarginal limit width old (some owner) (.ok (head, tail)) reserve translate handoff =
      (⟨old.estimate + charge, old.actual + charge⟩,
        match handoff (bins, 0, 0, 0, 0) with
        | .ok () => .ok (bins, 0, 0, 0, 0)
        | .error e => .error e) := by
  dsimp only
  rw [cpu_private_nonempty_born limit width old owner head tail qs reserve translate handoff
    valid size estimated actual done]
  cases handoff _ <;> simp [Except.map]

example (limit width : Nat) (old : PreparedAccounting.Counters)
    (owner : Option CpuPlanes) (head : Int) (tail : List Int)
    (reserve : PreparedMarginal → List Nat → Except Refusal Unit) (translate : Refusal → F)
    (handoff : PrivateCpuPayload → Except F Unit) (first : Refusal)
    (failed : (preparedMarginal limit old (owner.map (cpuOwner width)) head tail reserve ((owner.map CpuPlanes.precision).getD .f32)).2 =
      .error first) :
    privateCpuMarginal limit width old owner (.ok (head, tail)) reserve translate handoff =
      (old, .error (translate first)) :=
  cpu_private_first_native_refusal limit width old owner head tail reserve translate handoff first failed

example (limit width : Nat) (old : PreparedAccounting.Counters)
    (owner : Option CpuPlanes) (invalid : F)
    (reserve : PreparedMarginal → List Nat → Except Refusal Unit)
    (translate : Refusal → F) (handoff : PrivateCpuPayload → Except F Unit) :
    privateCpuMarginal limit width old owner (.error invalid) reserve translate handoff =
      (old, .error invalid) := rfl

#print axioms cpu_retained_basis
#print axioms cpu_owner_covers_full_basis
#print axioms cpu_private_nonempty_born
#print axioms cpu_private_first_native_refusal

end Marginal

namespace Marginal

-- Carrying past the selected bits must skip exactly the other bins.
private def clearMask (i sel : Nat) := i ^^^ (i &&& sel)

private theorem or_add_and (a b : Nat) : a + b = (a ||| b) + (a &&& b) := by
  induction b using Nat.div2Induction generalizing a with
  | ind b ih =>
    by_cases z : b = 0
    · simp [z]
    have high := ih (by omega) (a := a/2)
    rw [← Nat.or_div_two, ← Nat.and_div_two] at high
    have low1 := Nat.or_mod_two (a := a) (b := b)
    have low2 := Nat.and_mod_two_pow (a := a) (b := b) (n := 1)
    obtain (ha | ha) := Nat.mod_two_eq_zero_or_one a <;>
      obtain (hb | hb) := Nat.mod_two_eq_zero_or_one b <;>
      simp only [Nat.pow_one, ha, hb, Nat.zero_or, Nat.or_zero, Nat.or_self,
        Nat.zero_and, Nat.and_zero, Nat.and_self] at low1 low2 <;> omega

private theorem clear_split (i sel : Nat) : clearMask i sel + (i &&& sel) = i := by
  have cover : clearMask i sel ||| (i &&& sel) = i := by
    apply Nat.eq_of_testBit_eq
    intro j
    simp only [clearMask, Nat.testBit_xor, Nat.testBit_and, Nat.testBit_or]
    cases i.testBit j <;> cases sel.testBit j <;> decide
  have disjoint : clearMask i sel &&& (i &&& sel) = 0 := by
    apply Nat.eq_of_testBit_eq
    intro j
    simp only [clearMask, Nat.testBit_xor, Nat.testBit_and, Nat.zero_testBit]
    cases i.testBit j <;> cases sel.testBit j <;> decide
  rw [or_add_and, cover, disjoint, Nat.add_zero]

private theorem clear_half (i sel : Nat) :
    clearMask i sel / 2 = clearMask (i/2) (sel/2) := by
  simp only [clearMask, Nat.xor_div_two, Nat.and_div_two]

private theorem clear_grows (x sel : Nat) (full : x &&& sel = sel) :
    clearMask x sel < clearMask (x+1) sel := by
  have before := clear_split x sel
  have after := clear_split (x+1) sel
  have bound : (x+1) &&& sel ≤ sel := Nat.and_le_right
  omega

private theorem clear_successor (y : Nat) (x sel : Nat) (full : x &&& sel = sel) (lt : x < y) :
    clearMask (x+1) sel ≤ clearMask y sel := by
  induction y using Nat.strongRecOn generalizing x sel with
  | ind y ih =>
    by_cases equal : y = x+1
    · exact equal.symm ▸ Nat.le_refl _
    have mask := congrArg (· / 2) full
    rw [Nat.and_div_two] at mask
    have large : x/2 < y/2 := by omega
    have prev := clear_grows _ _ mask
    have bound := ih (y/2) (by omega) (x/2) (sel/2) mask large
    have first := clear_half (x+1) sel
    have last := clear_half y sel
    by_cases even : (x+1)%2 = 0
    · have h : clearMask (x+1) sel % 2 ≠ 1 := by
        simp [clearMask, even]
      rw [show (x+1)/2 = x/2+1 by omega] at first
      omega
    · rw [show (x+1)/2 = x/2 by omega] at first
      omega
private theorem mask_full (x sel : Nat) : (x ||| sel) &&& sel = sel := by
  apply Nat.eq_of_testBit_eq
  intro j
  simp only [Nat.testBit_and, Nat.testBit_or]
  cases x.testBit j <;> cases sel.testBit j <;> decide

private theorem clear_full (x sel : Nat) : clearMask (x ||| sel) sel = clearMask x sel := by
  apply Nat.eq_of_testBit_eq
  intro j
  simp only [clearMask, Nat.testBit_xor, Nat.testBit_and, Nat.testBit_or]
  cases x.testBit j <;> cases sel.testBit j <;> decide

theorem next_basis (x sel fixed : Nat) (atBin : x &&& sel = fixed) :
    let i := sourceNext x sel fixed
    i &&& sel = fixed ∧ x < i ∧ ∀ y, x < y → y &&& sel = fixed → i ≤ y := by
  let u := (x ||| sel) + 1
  have matchBin : (clearMask u sel ||| fixed) &&& sel = fixed := by
    rw [← atBin]
    apply Nat.eq_of_testBit_eq
    intro j
    simp only [clearMask, Nat.testBit_xor, Nat.testBit_and, Nat.testBit_or]
    cases u.testBit j <;> cases sel.testBit j <;> cases x.testBit j <;> decide
  have disjoint : clearMask u sel &&& fixed = 0 := by
    rw [← atBin]
    apply Nat.eq_of_testBit_eq
    intro j
    simp only [clearMask, Nat.testBit_xor, Nat.testBit_and, Nat.zero_testBit]
    cases u.testBit j <;> cases sel.testBit j <;> cases x.testBit j <;> decide
  change (clearMask u sel ||| fixed) &&& sel = fixed ∧ _
  refine ⟨matchBin, ?_⟩
  have value : sourceNext x sel fixed = clearMask u sel + fixed := by
    rw [or_add_and, disjoint, Nat.add_zero]
    rfl
  have grow : clearMask (x ||| sel) sel < clearMask u sel := clear_grows _ _ (mask_full x sel)
  rw [clear_full] at grow
  have xs := clear_split x sel
  rw [value]
  refine ⟨by omega, ?_⟩
  intro y lt good
  have above : (x ||| sel) < (y ||| sel) := by
    have := or_add_and x sel
    have := or_add_and y sel
    omega
  have least : clearMask u sel ≤ clearMask (y ||| sel) sel :=
    clear_successor _ _ _ (mask_full x sel) above
  rw [clear_full] at least
  have := clear_split y sel
  omega

theorem carry_fits {width x sel fixed : Nat} (inside : x < 2^width)
    (low : sel < 2^width) (same : x &&& sel = fixed) :
    (x ||| sel) + 1 ≤ 2^width ∧ sourceNext x sel fixed < 2^(width+1) := by
  have carry : (x ||| sel) + 1 ≤ 2^width := Nat.or_lt_two_pow inside low
  have bits : fixed < 2^width := same ▸ Nat.and_lt_two_pow x low
  have next : (x ||| sel) + 1 < 2^(width+1) := by rw [Nat.pow_succ]; omega
  have high := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_succ width)
  exact ⟨carry, Nat.or_lt_two_pow
    (Nat.xor_lt_two_pow next (Nat.and_lt_two_pow _ (Nat.lt_of_lt_of_le low high)))
    (Nat.lt_of_lt_of_le bits high)⟩

inductive Sweep (sel fixed limit : Nat) : Nat → List Nat → Prop
  | done (i : Nat) (out : limit ≤ i) : Sweep sel fixed limit i []
  | visit (i : Nat) (inside : i < limit) (tail : List Nat)
      (rest : Sweep sel fixed limit (sourceNext i sel fixed) tail) :
      Sweep sel fixed limit i (i :: tail)

private theorem ordered_sweep (sel fixed i start count : Nat)
    (good : i &&& sel = fixed) (lo : start ≤ i)
    (first : ∀ y, start ≤ y → y &&& sel = fixed → i ≤ y) :
    Sweep sel fixed (start + count) i
      ((List.range' start count).filter fun j => j &&& sel == fixed) := by
  induction count generalizing i start with
  | zero => exact .done _ lo
  | succ count ih =>
    rw [List.range'_succ, List.filter_cons, show start + (count+1) = start+1+count by omega]
    by_cases accepted : start &&& sel = fixed
    · have eq := first start (Nat.le_refl _) accepted
      have same : i = start := by omega
      subst i
      simp only [accepted, beq_self_eq_true, ↓reduceIte]
      obtain ⟨next, gt, least⟩ := next_basis start sel fixed good
      exact .visit _ (by omega) _ (ih _ (start+1) next gt least)
    · simp only [beq_iff_eq, accepted, ↓reduceIte]
      have gt : start < i := by
        apply Nat.lt_of_le_of_ne lo
        intro h
        exact accepted (h.symm ▸ good)
      exact ih i (start+1) good gt (fun y hy => first y (by omega))

def selectedMask (qs : List Nat) := qs.foldr (fun q m => 2^q ||| m) 0

private theorem selectedBit (qs : List Nat) (q : Nat) :
    (selectedMask qs).testBit q = decide (q ∈ qs) := by
  induction qs with
  | nil => simp [selectedMask]
  | cons a qs ih =>
    unfold selectedMask at *
    simp [Nat.testBit_or, Nat.testBit_two_pow, ih, eq_comm]

theorem selected_iff_pack (qs : List Nat) (valid : qs.Nodup)
    (i query : Nat) (bound : query < 2^qs.length) :
    i &&& selectedMask qs = Measurement.write query qs ↔ Measurement.pack i qs = query := by
  constructor
  · intro h
    apply Nat.eq_of_testBit_eq
    intro j
    by_cases hj : j < qs.length
    · have bits := congrArg (fun x : Nat => x.testBit qs[j]) h
      simp only [Nat.testBit_and, selectedBit, List.getElem_mem, decide_true, Bool.and_true,
        Measurement.written_bit query qs valid j hj] at bits
      rw [Measurement.packed_bit _ _ _ hj, bits]
    · have hi := Nat.pow_le_pow_right (by decide : 0 < 2) (show qs.length ≤ j by omega)
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (pack_lt i qs) hi),
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le bound hi)]
  · intro h
    apply Nat.eq_of_testBit_eq
    intro j
    rw [Nat.testBit_and, selectedBit]
    by_cases hj : j ∈ qs
    · obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hj
      rw [Measurement.written_bit query qs valid k hk, ← h, Measurement.packed_bit i qs k hk]
      simp
    · simp [hj, Measurement.unwritten query j qs hj]

theorem shared_sweep (qs : List Nat) (valid : qs.Nodup)
    (query limit : Nat) (bound : query < 2^qs.length) :
    Sweep (selectedMask qs) (Measurement.write query qs) limit (Measurement.write query qs)
      ((List.range limit).filter fun j => Measurement.pack j qs == query) := by
  let mask := selectedMask qs
  let fixed := Measurement.write query qs
  have fits : fixed &&& mask = fixed := by
    apply Nat.eq_of_testBit_eq
    intro j
    simp only [Nat.testBit_and, mask, selectedBit]
    by_cases h : j ∈ qs
    · simp [h]
    · simp [h, fixed, Measurement.unwritten query j qs h]
  have proof := ordered_sweep mask fixed fixed 0 limit fits (Nat.zero_le _) (by
    intro y _ hy
    exact hy ▸ (Nat.and_le_left (n := y) (m := mask)))
  rw [Nat.zero_add, ← List.range_eq_range'] at proof
  have same : ((List.range limit).filter fun j => Measurement.pack j qs == query) =
      ((List.range limit).filter fun j => j &&& mask == fixed) := by
    apply List.filter_congr
    intro j _
    apply Bool.eq_iff_iff.mpr
    simp only [beq_iff_eq, mask, fixed, selected_iff_pack qs valid j query bound]
  rw [same]
  exact proof

private theorem Sweep.unique {mask fixed limit start : Nat} {xs ys : List Nat}
    (left : Sweep mask fixed limit start xs) (right : Sweep mask fixed limit start ys) :
    xs = ys := by
  induction left generalizing ys with
  | done => cases right <;> first | rfl | omega
  | visit _ _ _ _ ih =>
    cases right with
    | done => omega
    | visit _ _ _ rest => exact congrArg (List.cons _) (ih rest)

theorem shared_result (qs : List Nat) (valid : qs.Nodup)
    (query limit : Nat) (bound : query < 2^qs.length) (mass : Nat → Rat) (indices : List Nat)
    (trace : Sweep (selectedMask qs) (Measurement.write query qs) limit
      (Measurement.write query qs) indices) :
    (indices.map mass).foldl sourceGather 0 =
      reference (fun i => Measurement.pack i qs)
        ((List.range limit).map fun i => (i, mass i)) query := by
  rw [trace.unique (shared_sweep qs valid query limit bound), ← gather_reference]
  simp only [gatherBin, binWeights, List.filter_map, List.map_map, Function.comp_def]

#print axioms shared_result
#print axioms shared_sweep

end Marginal
