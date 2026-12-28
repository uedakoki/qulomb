import ConditionalPath
import Mathlib.Tactic.Linarith

namespace TrajectoryTerminal

-- The checked PTX masks one loaded f32 to its 31-bit magnitude and keeps
-- the sign bit. Show the emitted wrapping predicates classify every magnitude.
def subtract32 (a b : Nat) : Nat := (a + 2^32 - b) % 2^32

theorem ptx_root_classification (mag : Nat) (negative : Bool) (bound : mag < 2^31) :
    let negativeNormal := decide (subtract32 mag 8388608 < 2130706432) && negative
    let negativeSubnormal := decide (subtract32 mag 1 < 8388607) && negative
    let zero := mag == 0
    let infinity := mag == 2139095040
    let nan := decide (2139095040 < mag)
    ((((zero || negativeSubnormal) || infinity) || nan) || negativeNormal) =
      (negative || zero || decide (2139095040 ≤ mag)) := by
  have norma : subtract32 mag 8388608 < 2130706432 ↔ 8388608 ≤ mag ∧ mag < 2139095040 := by
    unfold subtract32
    omega
  have subnorma : subtract32 mag 1 < 8388607 ↔ 0 < mag ∧ mag < 8388608 := by
    unfold subtract32
    omega
  have normalBit : decide (subtract32 mag 8388608 < 2130706432) =
      decide (8388608 ≤ mag ∧ mag < 2139095040) := Bool.eq_iff_iff.mpr (by simpa using norma)
  have subnormalBit : decide (subtract32 mag 1 < 8388607) =
      decide (0 < mag ∧ mag < 8388608) := Bool.eq_iff_iff.mpr (by simpa using subnorma)
  dsimp only
  rw [normalBit, subnormalBit]
  clear norma subnorma normalBit subnormalBit
  apply Bool.eq_iff_iff.mpr
  cases negative <;>
    simp only [Bool.or_eq_true_iff, Bool.and_eq_true_iff, decide_eq_true_eq, Nat.beq_eq_true_eq] <;>
    simp <;> omega

-- Mathematical tree with computational-basis leaves in little-endian index
-- order. Rounded partial sums on the physical backend are a separate premise.
inductive Tree where
  | leaf (mass : ℚ)
  | fork (left right : Tree)

def leaves : Tree → List ℚ
  | .leaf p => [p]
  | .fork l r => leaves l ++ leaves r

def mass (t : Tree) := (leaves t).sum

def nonnegative : Tree → Prop
  | .leaf p => 0 ≤ p
  | .fork l r => nonnegative l ∧ nonnegative r

theorem mass_nonnegative (t : Tree) (hh : nonnegative t) : 0 ≤ mass t := by
  induction t with
  | leaf p => simpa [mass, leaves, nonnegative] using hh
  | fork l r ihl ihr =>
    obtain ⟨hl, hr⟩ := hh
    have left := ihl hl
    have right := ihr hr
    simpa [mass, leaves, List.sum_append] using add_nonneg left right

@[simp] theorem mass_fork (l r : Tree) : mass (.fork l r) = mass l + mass r := by
  simp [mass, leaves, List.sum_append]

-- Follow only one branch and subtract the left subtree's mass on a right
-- turn after a positive left. The source guard skips an empty sibling.
def choose : Tree → ℚ → Nat
  | .leaf _, _ => 0
  | .fork l r, x =>
    if mass l ≤ 0 then (leaves l).length + choose r x
    else if mass r ≤ 0 ∨ x < mass l then choose l x
    else (leaves l).length + choose r (x - mass l)

def interval (weights : List ℚ) (index : Nat) (x : ℚ) : Prop :=
  index < weights.length ∧
    (weights.take index).sum ≤ x ∧ x < (weights.take (index+1)).sum

theorem left_interval (l r : List ℚ) (k : Nat) (x : ℚ)
    (h : interval l k x) : interval (l ++ r) k x := by
  obtain ⟨bound, before, after⟩ := h
  rw [interval, List.length_append,
    List.take_append_of_le_length (by omega : k ≤ l.length),
    List.take_append_of_le_length (by omega : k+1 ≤ l.length)]
  exact ⟨by omega, before, after⟩

theorem right_interval (l r : List ℚ) (k : Nat) (x : ℚ)
    (h : interval r k (x-l.sum)) : interval (l ++ r) (l.length+k) x := by
  obtain ⟨bound, before, after⟩ := h
  rw [interval, List.length_append, List.take_append, List.take_append, List.sum_append,
    List.sum_append]
  simp only [Nat.add_sub_cancel_left, Nat.add_assoc, List.take_of_length_le
    (by omega : l.length ≤ l.length+k), List.take_of_length_le
    (by omega : l.length ≤ l.length+(k+1))] at *
  exact ⟨by omega, by linarith, by linarith⟩

-- Independently use the interval in the flat prefix sum. This fixes both
-- little-endian order and the half-open equality boundary when mass is exact.
theorem choose_interval (t : Tree) (x : ℚ) (good : nonnegative t)
    (start : 0 ≤ x) (inside : x < mass t) : interval (leaves t) (choose t x) x := by
  induction t generalizing x with
  | leaf p => simpa [mass, leaves, interval, choose, start] using inside
  | fork l r ihl ihr =>
    obtain ⟨gl, gr⟩ := good
    have nl := mass_nonnegative l gl
    have nr := mass_nonnegative r gr
    rw [mass_fork] at inside
    change interval (leaves l ++ leaves r) _ x
    by_cases hl : mass l ≤ 0
    · have zero : mass l = 0 := le_antisymm hl nl
      have hr := ihr x gr start (by linarith)
      have shifted : interval (leaves r) (choose r x) (x - (leaves l).sum) := by
        change interval (leaves r) (choose r x) (x - mass l)
        simpa [zero] using hr
      simpa [choose, hl] using right_interval (leaves l) (leaves r) _ x shifted
    · by_cases hr : mass r ≤ 0 ∨ x < mass l
      · have h : x < mass l := by rcases hr with p | p <;> linarith
        simpa [choose, hl, hr] using left_interval (leaves l) (leaves r) _ x (ihl x gl start h)
      · have h : mass l ≤ x := le_of_not_gt (fun h => hr (.inr h))
        have q := ihr (x - mass l) gr (by linarith) (by linarith)
        simpa [choose, hl, hr] using right_interval (leaves l) (leaves r) _ x q

theorem selected_leaf_positive (t : Tree) (x : ℚ) (good : nonnegative t)
    (lo : 0 ≤ x) (hi : x < mass t) :
    ∃ p : choose t x < (leaves t).length, 0 < (leaves t)[choose t x]'p := by
  obtain ⟨p, before, after⟩ := choose_interval t x good lo hi
  refine ⟨p, ?_⟩
  rw [List.take_succ_eq_append_getElem p, List.sum_append] at after
  simp only [List.sum_cons, List.sum_nil, add_zero] at after
  linarith

-- Reuse the existing result for a normalized path with any number of Kraus branches.
-- θ*(root mass) selects the final unnormalized leaf on the same interval;
-- the branch weights cancel exactly. Neither side is a finite-shot identity.
theorem chosen_path_mass (t : Tree) (x initial : ℚ) (prefixes : List ℚ)
    (good : nonnegative t) (lo : 0 ≤ x) (hi : x < mass t)
    (prefixPositive : ∀ m ∈ prefixes, 0 < m) :
    ∃ p : choose t x < (leaves t).length,
      let weight := (leaves t)[choose t x]'p
      0 < weight ∧ ConditionalPath.countPath initial prefixes weight = weight / initial := by
  obtain ⟨p, pos⟩ := selected_leaf_positive t x good lo hi
  exact ⟨p, pos, ConditionalPath.conditional_telescope _ _ _ prefixPositive⟩

-- All reads at one launch level come from the next level; no worker can
-- overwrite an input read by another worker in the same launch.
theorem level_layout (len first lane other : Nat)
    (covered : 2*first ≤ len) (active : lane < first) (activeOther : other < first) :
    first + lane < 2*len ∧
      (first + lane)*2+1 < 2*len ∧
      first + other < (first + lane)*2 ∧
      (first + lane = first + other ↔ lane = other) := by
  omega

theorem heap_output (len node : Nat) (terminal : len ≤ node) (inTree : node < 2*len) :
    node - len < len := by omega

-- Converting a [0,1) host draw to f32 can give 1. An exact-mass tree's
-- terminal case prefers the final positive leaf, not out-of-range or zero.
def lastPositive : Tree → Nat
  | .leaf _ => 0
  | .fork l r =>
    if 0 < mass r then (leaves l).length + lastPositive r else lastPositive l

theorem choose_upper_endpoint (t : Tree) (x : ℚ) (good : nonnegative t)
    (someMass : 0 < mass t) (endpoint : mass t ≤ x) : choose t x = lastPositive t := by
  induction t generalizing x with
  | leaf _ => rfl
  | fork l r ihl ihr =>
    obtain ⟨gl, gr⟩ := good
    have nl := mass_nonnegative l gl
    have nr := mass_nonnegative r gr
    rw [mass_fork] at someMass endpoint
    by_cases hl : mass l ≤ 0
    · have pos : 0 < mass r := by linarith
      simpa [choose, lastPositive, hl, pos] using congrArg ((leaves l).length + ·)
        (ihr x gr pos (by linarith))
    · by_cases hr : mass r ≤ 0
      · have pos : 0 < mass l := by linarith
        simpa [choose, lastPositive, hl, hr, not_lt.mpr hr] using ihl x gl pos (by linarith)
      · have pos : 0 < mass r := lt_of_not_ge hr
        have no : ¬ x < mass l := by linarith
        simpa [choose, lastPositive, hl, hr, pos, no] using congrArg ((leaves l).length + ·)
          (ihr (x - mass l) gr pos (by linarith))

abbrev Rows := List (Nat × Nat)
def addRow (key : Nat) : Rows → Rows
  | [] => [(key,1)]
  | (k,n) :: tail =>
    if key < k then (key,1) :: (k,n) :: tail
    else if key = k then (k,n+1) :: tail
    else (k,n) :: addRow key tail
def totalRows (rows : Rows) : Nat := (rows.map Prod.snd).sum

theorem add_total (key : Nat) (rows : Rows) :
    totalRows (addRow key rows) = totalRows rows + 1 := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    rcases r with ⟨k,n⟩
    by_cases h : key < k
    · simp [addRow, h, totalRows]; omega
    · by_cases eq : key = k
      · simp [addRow, eq, totalRows]; omega
      · simp only [addRow, h, eq, ite_false, totalRows, List.map_cons, List.sum_cons] at ih ⊢
        omega

theorem add_keys (key : Nat) (rows : Rows) (entry : Nat × Nat) (h : entry ∈ addRow key rows) :
    entry.1 = key ∨ ∃ n, (entry.1,n) ∈ rows := by
  induction rows with
  | nil => simp [addRow] at h; simp [h]
  | cons r tail ih =>
    rcases r with ⟨k,n⟩
    by_cases lt : key < k
    · simp [addRow, lt] at h
      rcases h with rfl | rfl | h
      · exact .inl rfl
      · exact .inr ⟨n, by simp⟩
      · exact .inr ⟨entry.2, List.mem_cons_of_mem _ h⟩
    · by_cases eq : key = k
      · simp [addRow, eq] at h
        rcases h with rfl | h
        · exact .inl eq.symm
        · exact .inr ⟨entry.2, List.mem_cons_of_mem _ h⟩
      · simp [addRow, lt, eq] at h
        rcases h with rfl | h
        · exact .inr ⟨n, by simp⟩
        · rcases ih h with atKey | ⟨n, hOld⟩
          · exact .inl atKey
          · exact .inr ⟨n, List.mem_cons_of_mem _ hOld⟩

theorem add_preserves_sorted (key : Nat) (rows : Rows)
    (sorted : rows.Pairwise (fun x y => x.1 < y.1)) :
    (addRow key rows).Pairwise (fun x y => x.1 < y.1) := by
  induction rows with
  | nil => simp [addRow]
  | cons r tail ih =>
    rcases r with ⟨k,n⟩
    obtain ⟨gtHead, ordered⟩ := List.pairwise_cons.mp sorted
    by_cases lt : key < k
    · simp [addRow, lt, List.pairwise_cons, sorted]
      exact fun a b hb => lt_trans lt (gtHead (a,b) hb)
    · by_cases eq : key = k
      · simp [addRow, eq, List.pairwise_cons, ordered]
        exact fun a b hb => gtHead (a,b) hb
      · simp only [addRow, lt, eq, ite_false]
        apply List.pairwise_cons.mpr
        refine ⟨?_, ih ordered⟩
        intro y hy
        rcases add_keys key tail y hy with hk | ⟨c, inTail⟩
        · dsimp; omega
        · exact gtHead (y.1,c) inTail

-- Per-shot errors never return the collected prefix. The outcome validity
-- check and checked-count increment are part of the observed step.
def collect {E} (step : Nat → Except E Nat) (rows : Rows) : List Nat → Except E Rows
  | [] => .ok rows
  | shot :: rest =>
    match step shot with
    | .error e => .error e
    | .ok key => collect step (addRow key rows) rest

theorem complete_count {E} (step : Nat → Except E Nat) (rows output : Rows) (shots : List Nat)
    (h : collect step rows shots = .ok output) :
    totalRows output = totalRows rows + shots.length := by
  induction shots generalizing rows with
  | nil =>
    have same : rows = output := Except.ok.inj h
    simp [same]
  | cons shot rest ih =>
    cases next : step shot with
    | error e => simp [collect, next] at h
    | ok key =>
      have q := ih _ (by simpa [collect, next] using h)
      simp only [add_total] at q
      simp only [List.length_cons]
      omega

theorem complete_sorted {E} (step : Nat → Except E Nat) (rows output : Rows) (shots : List Nat)
    (sorted : rows.Pairwise (fun x y => x.1 < y.1)) (h : collect step rows shots = .ok output) :
    output.Pairwise (fun x y => x.1 < y.1) := by
  induction shots generalizing rows with
  | nil =>
    have same : rows = output := Except.ok.inj h
    exact same ▸ sorted
  | cons shot rest ih =>
    cases next : step shot with
    | error e => simp [collect, next] at h
    | ok key => exact ih _ (add_preserves_sorted _ _ sorted) (by simpa [collect, next] using h)

theorem first_error_no_rows {E} (step : Nat → Except E Nat) (rows committed : Rows)
    (complete pending : List Nat) (failed : Nat) (err : E)
    (allBefore : collect step rows complete = .ok committed) (h : step failed = .error err) :
    collect step rows (complete ++ failed :: pending) = .error err := by
  induction complete generalizing rows with
  | nil => simp [collect, h]
  | cons done rest ih =>
    cases before : step done with
    | ok key =>
      have next := ih (addRow key rows) (by simpa [collect, before] using allBefore)
      simpa [collect, before] using next
    | error e => simp [collect, before] at allBefore

#print axioms ptx_root_classification
#print axioms choose_interval
#print axioms chosen_path_mass
#print axioms choose_upper_endpoint
#print axioms level_layout
#print axioms add_preserves_sorted
#print axioms complete_count
#print axioms complete_sorted
#print axioms first_error_no_rows

end TrajectoryTerminal
